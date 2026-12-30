"""Unit tests for the checkpointed incident service.

No Ollama, PostgreSQL or real graph execution is required. The tests use
the real service and controlled graph responses. PostgreSQL durability
must be verified separately using the live integration smoke test.
"""

import asyncio
import unittest

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

from app.graphs.bounded_incident_triage_graph import checkpoint_config
from app.services.checkpointed_incident_service import (
    CheckpointSummary,
    CheckpointedIncidentService,
    HumanInputRequiredError,
    InvestigationBusyError,
    InvestigationExecutionError,
    InvestigationNotFoundError,
    InvestigationNotResumableError,
    InvestigationView,
)


# -----------------------------------------------------------
# Test fixtures
# -----------------------------------------------------------

def make_snapshot(
    thread_id: str,
    *,
    checkpoint_id: str | None = "checkpoint-001",
    step: int = 5,
    pending_nodes: tuple[str, ...] = ("evaluate_evidence",),
    values: dict | None = None,
    tasks: tuple = (),
    interrupts: tuple = (),
):
    """Create the subset of StateSnapshot fields the service reads."""

    config = checkpoint_config(thread_id)

    if checkpoint_id is not None:
        config["configurable"]["checkpoint_id"] = checkpoint_id

    return SimpleNamespace(
        values=deepcopy(values) if values is not None else {},
        next=pending_nodes,
        config=config,
        metadata={"step": step},
        created_at="2026-12-30T01:00:00+00:00",
        tasks=tasks,
        interrupts=interrupts,
    )


def completed_values() -> dict:

    return {
        "question": "Investigate an FX booking timeout.",
        "guidance": "Verify the original payment and FX booking state.",
        "termination_reason": "NO_RETRYABLE_FAILURE",
        "evidence_status": "COMPLETE",
        "retry_count": 0,
        "attempt_counts": {"rag": 1},
        "answer_mode": "ADVISORY_ONLY",
        "verified_live_data": False,
        "actions_executed": False,

        # Internal state must not be returned in the public result.
        "retry_target": "rag",
        "parallel_tool_calls": 2,
        "parallel_tool_results": [{"internal": "test evidence"}],
    }


def mock_graph() -> Mock:

    graph = Mock(name="compiled_graph")
    graph.checkpointer = object()
    graph.ainvoke = AsyncMock(return_value={})
    graph.aget_state = AsyncMock()

    # History is an async iterator, not a coroutine.
    graph.aget_state_history = Mock()

    return graph


# -----------------------------------------------------------
# Service tests
# -----------------------------------------------------------

class TestCheckpointedWorkflow(unittest.IsolatedAsyncioTestCase):

    def setUp(self):

        self.thread_id = str(uuid4())

        self.payload = {
            "question": "Investigate an FX booking timeout.",
            "service_name": "payment-service",
            "environment": "production",
        }

        self.graph = mock_graph()

        self.service = CheckpointedIncidentService(
            graph=self.graph,
        )

    def completed_snapshot(self):

        return make_snapshot(
            self.thread_id,
            checkpoint_id="checkpoint-final",
            step=9,
            pending_nodes=(),
            values=completed_values(),
        )

    def pending_snapshot(self):

        return make_snapshot(self.thread_id)

    def configure_new_thread(self, *, paused: bool):

        # The service generates the thread ID. Return a snapshot
        # whose configuration matches the thread actually requested.
        def read_snapshot(config):

            thread_id = config["configurable"]["thread_id"]

            if paused:
                return make_snapshot(thread_id)

            return make_snapshot(
                thread_id,
                checkpoint_id="checkpoint-final",
                pending_nodes=(),
                values=completed_values(),
            )

        self.graph.aget_state.side_effect = read_snapshot

    def test_requires_explicit_checkpointer(self):

        for checkpointer in (None, False, True):

            with self.subTest(checkpointer=checkpointer):

                graph = mock_graph()
                graph.checkpointer = checkpointer

                with self.assertRaises(ValueError):
                    CheckpointedIncidentService(graph)

    async def test_start_completes(self):

        self.configure_new_thread(paused=False)

        response = await self.service.start(self.payload)

        self.assertIsInstance(response, InvestigationView)
        self.assertEqual(response.status, "COMPLETED")
        self.assertEqual(response.checkpoint_id, "checkpoint-final")
        self.assertEqual(str(UUID(response.thread_id)), response.thread_id)
        self.assertIsNotNone(response.result)
        self.assertFalse(response.result["verified_live_data"])
        self.assertFalse(response.result["actions_executed"])

        self.graph.ainvoke.assert_awaited_once_with(
            self.payload,
            config=checkpoint_config(response.thread_id),
            durability="sync",
            interrupt_after=None,
        )
        self.graph.aget_state.assert_awaited_once_with(
            checkpoint_config(response.thread_id)
        )

    async def test_start_pauses_after_first_pass(self):

        self.configure_new_thread(paused=True)

        response = await self.service.start(
            self.payload,
            pause_after_first_pass=True,
        )

        self.assertEqual(response.status, "PENDING")
        self.assertEqual(
            response.pending_nodes,
            ["evaluate_evidence"],
        )
        self.assertIsNone(response.result)

        self.graph.ainvoke.assert_awaited_once_with(
            self.payload,
            config=checkpoint_config(response.thread_id),
            durability="sync",
            interrupt_after=["record_initial_attempts"],
        )

    async def test_separate_starts_use_unique_thread_ids(self):

        self.configure_new_thread(paused=False)

        first = await self.service.start(self.payload)
        second = await self.service.start(self.payload)

        self.assertNotEqual(first.thread_id, second.thread_id)
        self.assertEqual(self.graph.ainvoke.await_count, 2)

        actual_ids = [
            call.kwargs["config"]["configurable"]["thread_id"]
            for call in self.graph.ainvoke.await_args_list
        ]

        self.assertEqual(
            actual_ids,
            [first.thread_id, second.thread_id],
        )

    async def test_start_copies_input(self):

        self.configure_new_thread(paused=False)

        payload = {
            **self.payload,
            "tool_options": {"get_recent_errors": {"limit": 5}},
        }

        async def mutate_received_input(received, **kwargs):
            received["tool_options"]["get_recent_errors"]["limit"] = 1
            return {}

        self.graph.ainvoke.side_effect = mutate_received_input

        await self.service.start(payload)

        self.assertEqual(
            payload["tool_options"]["get_recent_errors"]["limit"],
            5,
        )

    async def test_inspect_does_not_execute_graph(self):

        self.graph.aget_state.return_value = self.pending_snapshot()

        response = await self.service.inspect(self.thread_id)

        self.assertEqual(response.thread_id, self.thread_id)
        self.assertEqual(response.status, "PENDING")
        self.assertEqual(response.step, 5)
        self.assertEqual(response.pending_nodes, ["evaluate_evidence"])
        self.assertIsNone(response.result)

        self.graph.aget_state.assert_awaited_once_with(
            checkpoint_config(self.thread_id)
        )
        self.graph.ainvoke.assert_not_awaited()

    async def test_resume_uses_same_thread_and_none_input(self):

        self.graph.aget_state.side_effect = [
            self.pending_snapshot(),
            self.completed_snapshot(),
        ]

        response = await self.service.resume(self.thread_id)

        self.assertEqual(response.status, "COMPLETED")
        self.assertEqual(response.thread_id, self.thread_id)
        self.assertEqual(response.checkpoint_id, "checkpoint-final")

        self.graph.ainvoke.assert_awaited_once_with(
            None,
            config=checkpoint_config(self.thread_id),
            durability="sync",
            interrupt_after=None,
        )
        self.assertEqual(self.graph.aget_state.await_count, 2)

    async def test_completed_investigation_is_not_reexecuted(self):

        self.graph.aget_state.return_value = self.completed_snapshot()

        first = await self.service.resume(self.thread_id)
        second = await self.service.resume(self.thread_id)

        self.assertEqual(first.status, "COMPLETED")
        self.assertEqual(first.checkpoint_id, second.checkpoint_id)
        self.assertEqual(first.result, second.result)
        self.graph.ainvoke.assert_not_awaited()

    async def test_completed_result_hides_internal_fields(self):

        snapshot = self.completed_snapshot()

        self.graph.aget_state.return_value = snapshot

        response = await self.service.inspect(self.thread_id)
        result = response.result

        self.assertIsNotNone(result)
        self.assertEqual(
            result["guidance"],
            snapshot.values["guidance"],
        )

        self.assertNotIn("retry_target", result)
        self.assertNotIn("parallel_tool_calls", result)
        self.assertNotIn("parallel_tool_results", result)

        # Mutating the returned result must not change saved state.
        result["attempt_counts"]["rag"] = 99
        self.assertEqual(snapshot.values["attempt_counts"]["rag"], 1)

    async def test_unknown_thread_is_rejected(self):

        self.graph.aget_state.return_value = make_snapshot(
            self.thread_id,
            checkpoint_id=None,
            pending_nodes=(),
        )

        with self.assertRaises(InvestigationNotFoundError) as caught:
            await self.service.resume(self.thread_id)

        self.assertEqual(caught.exception.thread_id, self.thread_id)
        self.graph.ainvoke.assert_not_awaited()

    async def test_invalid_thread_id_is_rejected_before_io(self):

        for operation in (
            self.service.inspect,
            self.service.resume,
            self.service.history,
        ):

            with self.subTest(operation=operation.__name__):

                with self.assertRaises(ValueError):
                    await operation("invalid-uuid")

        self.graph.aget_state.assert_not_awaited()
        self.graph.ainvoke.assert_not_awaited()
        self.graph.aget_state_history.assert_not_called()

    async def test_invalid_payload_is_rejected_before_execution(self):

        invalid_inputs = [
            None,
            {},
            {"question": ""},
            {"question": "   "},
            {"question": 42},
            {**self.payload, "guidance": "Injected result"},
            {**self.payload, "thread_id": self.thread_id},
        ]

        for payload in invalid_inputs:

            with self.subTest(payload=payload):

                with self.assertRaises(ValueError):
                    await self.service.start(payload)

        self.graph.ainvoke.assert_not_awaited()

    async def test_human_input_interrupt_cannot_be_bypassed(self):

        interrupt = SimpleNamespace(value="Human input required")

        # Both snapshot-level and task-level reporting are supported.
        for kwargs in (
            {"interrupts": (interrupt,)},
            {
                "tasks": (
                    SimpleNamespace(
                        interrupts=(interrupt,),
                        error=None,
                    ),
                ),
            },
        ):

            with self.subTest(kwargs=kwargs):

                self.graph.aget_state.return_value = make_snapshot(
                    self.thread_id,
                    **kwargs,
                )

                inspected = await self.service.inspect(self.thread_id)
                self.assertEqual(inspected.status, "WAITING_FOR_INPUT")

                with self.assertRaises(HumanInputRequiredError):
                    await self.service.resume(self.thread_id)

        self.graph.ainvoke.assert_not_awaited()

    async def test_failed_task_status_and_retryable_pending_node(self):

        failed = make_snapshot(
            self.thread_id,
            tasks=(
                SimpleNamespace(
                    error="Temporary task failure",
                    interrupts=(),
                ),
            ),
        )

        self.graph.aget_state.return_value = failed

        inspected = await self.service.inspect(self.thread_id)

        self.assertEqual(inspected.status, "FAILED")
        self.assertIsNone(inspected.result)

        self.graph.aget_state.side_effect = [
            failed,
            self.completed_snapshot(),
        ]

        resumed = await self.service.resume(self.thread_id)

        self.assertEqual(resumed.status, "COMPLETED")
        self.graph.ainvoke.assert_awaited_once_with(
            None,
            config=checkpoint_config(self.thread_id),
            durability="sync",
            interrupt_after=None,
        )

    async def test_no_pending_nodes_without_finalization_is_incomplete(self):

        self.graph.aget_state.return_value = make_snapshot(
            self.thread_id,
            pending_nodes=(),
            values={
                "guidance": "Partial result",
                "termination_reason": None,
            },
        )

        response = await self.service.inspect(self.thread_id)

        self.assertEqual(response.status, "INCOMPLETE")
        self.assertIsNone(response.result)

        with self.assertRaises(InvestigationNotResumableError):
            await self.service.resume(self.thread_id)

        self.graph.ainvoke.assert_not_awaited()

    async def test_start_error_preserves_thread_id(self):

        failure = RuntimeError("Simulated provider failure")
        self.graph.ainvoke.side_effect = failure

        with self.assertRaises(InvestigationExecutionError) as caught:
            await self.service.start(self.payload)

        error = caught.exception
        config = self.graph.ainvoke.await_args.kwargs["config"]

        self.assertEqual(
            error.thread_id,
            config["configurable"]["thread_id"],
        )
        self.assertIs(error.__cause__, failure)
        self.graph.aget_state.assert_not_awaited()

    async def test_resume_releases_guard_after_execution_error(self):

        self.graph.aget_state.side_effect = [
            self.pending_snapshot(),
            self.pending_snapshot(),
            self.completed_snapshot(),
        ]

        self.graph.ainvoke.side_effect = [
            RuntimeError("Temporary graph failure"),
            {},
        ]

        with self.assertRaises(InvestigationExecutionError):
            await self.service.resume(self.thread_id)

        # Second execution must be allowed after the first failure.
        resumed = await self.service.resume(self.thread_id)

        self.assertEqual(resumed.status, "COMPLETED")
        self.assertEqual(self.graph.ainvoke.await_count, 2)

    async def test_duplicate_resume_is_rejected_while_active(self):

        entered = asyncio.Event()
        release = asyncio.Event()

        self.graph.aget_state.side_effect = [
            self.pending_snapshot(),
            self.completed_snapshot(),
            self.completed_snapshot(),
        ]

        async def execute(payload, **kwargs):
            entered.set()
            await release.wait()
            return {}

        self.graph.ainvoke.side_effect = execute

        first_task = asyncio.create_task(
            self.service.resume(self.thread_id)
        )

        try:
            await asyncio.wait_for(entered.wait(), timeout=5)

            with self.assertRaises(InvestigationBusyError) as caught:
                await self.service.resume(self.thread_id)

            self.assertEqual(caught.exception.thread_id, self.thread_id)
            self.assertEqual(self.graph.ainvoke.await_count, 1)

        finally:
            release.set()
            # Always clean up the task, even when an assertion fails.
            first_result = await asyncio.wait_for(first_task, timeout=5)

        self.assertEqual(first_result.status, "COMPLETED")

        repeated = await self.service.resume(self.thread_id)

        self.assertEqual(repeated.checkpoint_id, first_result.checkpoint_id)
        self.assertEqual(self.graph.ainvoke.await_count, 1)

    async def test_history_returns_bounded_checkpoint_summaries(self):

        earlier = self.pending_snapshot()
        latest = self.completed_snapshot()

        async def history_iterator():
            yield latest
            yield earlier

        self.graph.aget_state_history.side_effect = (
            lambda *args, **kwargs: history_iterator()
        )

        history = await self.service.history(self.thread_id, limit=2)

        self.assertEqual(len(history), 2)
        self.assertTrue(
            all(isinstance(item, CheckpointSummary) for item in history)
        )
        self.assertEqual(
            [item.checkpoint_id for item in history],
            ["checkpoint-final", "checkpoint-001"],
        )
        self.assertEqual(
            [item.status for item in history],
            ["COMPLETED", "PENDING"],
        )

        self.assertNotIn("result", history[0].model_dump())

        self.graph.aget_state_history.assert_called_once_with(
            checkpoint_config(self.thread_id),
            limit=2,
        )
        self.graph.ainvoke.assert_not_awaited()

    async def test_empty_history_is_not_found(self):

        async def empty_history():
            for snapshot in ():
                yield snapshot

        self.graph.aget_state_history.side_effect = (
            lambda *args, **kwargs: empty_history()
        )

        with self.assertRaises(InvestigationNotFoundError) as caught:
            await self.service.history(self.thread_id)

        self.assertEqual(caught.exception.thread_id, self.thread_id)

    async def test_invalid_history_limit(self):

        for limit in (0, -1, 101, True, 1.5, "20"):

            with self.subTest(limit=limit):

                with self.assertRaises(ValueError):
                    await self.service.history(
                        self.thread_id,
                        limit=limit,
                    )

        self.graph.aget_state_history.assert_not_called()


if __name__ == "__main__":

    unittest.main(verbosity=2)
