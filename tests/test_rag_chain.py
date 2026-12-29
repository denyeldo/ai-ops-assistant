import json
import unittest

from unittest.mock import Mock, AsyncMock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langchain_ollama import ChatOllama
from pydantic import ValidationError

from app.rag.vector_store import RunbookVectorStore

from app.rag.scored_retriever import (
    ScoredDocument,
    RetrievalResult,
)

from app.rag.context_builder import (
    RAGContextBuilder,
)

from app.schemas.rag import (
    RAGRequest,
    RAGAnswer,
)

from app.schemas.rag_generation import (
    GroundedRAGAnswer,
    GroundedStatement,
    build_grounded_answer_schema,
)

from app.schemas.runbook_filter import RunbookMetadataFilter

from app.chains.rag_chain import (
    RAGChain,
    RAGGenerationError,
)


def create_document(
    chunk_index: int = 0,
    content: str = "Verify original FX booking status.",
) -> Document:

    chunk_id = (
        f"fx-timeout-runbook:{chunk_index}"
    )

    return Document(
        id=chunk_id,
        page_content=content,
        metadata={
            "chunk_id": chunk_id,
            "document_id": "fx-timeout-runbook",
            "source": "fx-timeout-runbook.txt",
            "chunk_index": chunk_index,
            "document_type": "runbook",
        },
    )


def create_retrieval_result(
    documents: list[Document],
) -> RetrievalResult:

    matches = tuple(
        ScoredDocument(
            document=document,
            distance=0.1,
            similarity=0.9,
        )
        for document in documents
    )

    return RetrievalResult(
        query="FX timeout",
        top_k=max(1, len(matches)),
        min_similarity=0.5,
        candidate_count=len(matches),
        matches=matches,
    )


def create_model_output(
    answer: GroundedRAGAnswer | RAGAnswer,
) -> dict:

    return {
        "raw": AIMessage(
            content=answer.model_dump_json(),
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 30,
                "total_tokens": 150,
            },
        ),
        "parsed": answer,
        "parsing_error": None,
    }


class TestRAGContextBuilder(
    unittest.TestCase
):

    def test_context_serialization(self):

        document = create_document()

        retrieval_result = (
            create_retrieval_result(
                [document]
            )
        )

        builder = RAGContextBuilder()

        context = builder.build(
            retrieval_result
        )

        self.assertTrue(
            context.has_context
        )

        self.assertEqual(
            context.source_count,
            1,
        )

        entries = json.loads(
            context.context
        )

        self.assertEqual(
            entries[0]["source_id"],
            "S1",
        )

        self.assertEqual(
            entries[0]["chunk_id"],
            document.id,
        )

        self.assertEqual(
            entries[0]["excerpt"],
            document.page_content,
        )

        self.assertNotIn(
            "similarity",
            entries[0],
        )

    def test_duplicate_chunks_removed(self):

        document = create_document()

        retrieval_result = (
            create_retrieval_result(
                [document, document]
            )
        )

        context = RAGContextBuilder().build(
            retrieval_result
        )

        self.assertEqual(
            context.source_count,
            1,
        )

        self.assertEqual(
            context.omitted_count,
            1,
        )

    def test_invalid_metadata_excluded(self):

        document = create_document()

        document.metadata["chunk_id"] = (
            "incorrect-chunk-id"
        )

        retrieval_result = (
            create_retrieval_result(
                [document]
            )
        )

        context = RAGContextBuilder().build(
            retrieval_result
        )

        self.assertFalse(
            context.has_context
        )

        self.assertEqual(
            context.source_count,
            0,
        )

        self.assertEqual(
            context.omitted_count,
            1,
        )

    def test_context_budget_enforced(self):

        document = create_document()

        retrieval_result = (
            create_retrieval_result(
                [document]
            )
        )

        builder = RAGContextBuilder(
            max_context_chars=2,
        )

        context = builder.build(
            retrieval_result
        )

        self.assertFalse(
            context.has_context
        )

        self.assertEqual(
            context.context,
            "[]",
        )

        self.assertEqual(
            context.character_count,
            2,
        )

    def test_maximum_sources_enforced(self):

        documents = [
            create_document(0),
            create_document(1),
            create_document(2),
        ]

        retrieval_result = (
            create_retrieval_result(
                documents
            )
        )

        builder = RAGContextBuilder(
            max_sources=2,
        )

        context = builder.build(
            retrieval_result
        )

        self.assertEqual(
            context.source_count,
            2,
        )

        self.assertEqual(
            context.omitted_count,
            1,
        )

    def test_empty_retrieval_result(self):

        retrieval_result = (
            create_retrieval_result([])
        )

        context = RAGContextBuilder().build(
            retrieval_result
        )

        self.assertFalse(
            context.has_context
        )

        self.assertEqual(
            context.sources,
            (),
        )

        self.assertEqual(
            context.omitted_count,
            0,
        )


class TestGroundedGenerationSchema(unittest.TestCase):

    def setUp(self):
        self.schema = build_grounded_answer_schema(("S1", "S2"))

    def test_real_source_ids_in_schema(self):
        properties = self.schema.model_json_schema()["$defs"]
        statement = properties["ContextGroundedStatement"]
        self.assertEqual(
            statement["properties"]["source_id"]["enum"],
            ["S1", "S2"],
        )

    def test_fabricated_source_id_rejected(self):
        with self.assertRaises(ValidationError):
            self.schema.model_validate({
                "status": "ANSWERED",
                "statements": [
                    {"source_id": "S174", "text": "Invalid source."},
                ],
            })

    def test_inline_citation_text_rejected(self):
        with self.assertRaises(ValidationError):
            self.schema.model_validate({
                "status": "ANSWERED",
                "statements": [
                    {"source_id": "S1", "text": "Verify status [S2]."},
                ],
            })

    def test_answered_requires_statements(self):
        with self.assertRaises(ValidationError):
            self.schema.model_validate({
                "status": "ANSWERED",
                "statements": [],
            })

    def test_insufficient_context_requires_empty_statements(self):
        with self.assertRaises(ValidationError):
            self.schema.model_validate({
                "status": "INSUFFICIENT_CONTEXT",
                "statements": [
                    {"source_id": "S1", "text": "Unexpected claim."},
                ],
            })

    def test_statement_count_limit(self):
        with self.assertRaises(ValidationError):
            self.schema.model_validate({
                "status": "ANSWERED",
                "statements": [
                    {"source_id": "S1", "text": "Verify status."}
                    for _ in range(13)
                ],
            })

    def test_statement_length_limit(self):
        with self.assertRaises(ValidationError):
            self.schema.model_validate({
                "status": "ANSWERED",
                "statements": [{"source_id": "S1", "text": "x" * 601}],
            })

    def test_duplicate_source_ids_rejected_when_building_schema(self):
        with self.assertRaises(ValueError):
            build_grounded_answer_schema(("S1", "S1"))

    def test_empty_source_ids_rejected_when_building_schema(self):
        with self.assertRaises(ValueError):
            build_grounded_answer_schema(())

    def test_schema_rendering_deduplicates_citations(self):
        result = self.schema.model_validate({
            "status": "ANSWERED",
            "statements": [
                {"source_id": "S2", "text": "Collect logs."},
                {"source_id": "S1", "text": "Verify status."},
                {"source_id": "S2", "text": "Collect timestamps."},
            ],
        }).to_rag_answer()

        self.assertEqual(result.citation_ids, ["S2", "S1"])
        self.assertEqual(
            result.answer,
            "Collect logs. [S2]\n\n"
            "Verify status. [S1]\n\n"
            "Collect timestamps. [S2]",
        )

    def test_extra_fields_rejected(self):
        with self.assertRaises(ValidationError):
            self.schema.model_validate({
                "status": "ANSWERED",
                "statements": [
                    {"source_id": "S1", "text": "Verify status."},
                ],
                "citation_ids": ["S1"],
            })


class TestRAGChain(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.document = create_document()
        self.store = Mock(spec=RunbookVectorStore)
        self.store.similarity_search_with_score = AsyncMock(
            return_value=[(self.document, 0.1)],
        )

        # A bound schema represents the actual context available to the LLM.
        schema = build_grounded_answer_schema(("S1",))
        answer = schema.model_validate({
            "status": "ANSWERED",
            "statements": [
                {
                    "source_id": "S1",
                    "text": "Verify original FX booking status.",
                },
            ],
        })

        self.model_call = AsyncMock(
            return_value=create_model_output(answer),
        )

        async def fake_generate(prompt_value):
            return await self.model_call(prompt_value)

        self.chat_model = Mock(spec=ChatOllama)
        self.chat_model.model = "mock-ollama-model"
        self.chat_model.with_structured_output.return_value = (
            RunnableLambda(fake_generate)
        )

        self.chain = RAGChain(
            vector_store=self.store,
            chat_model=self.chat_model,
        )
        self.request = RAGRequest(
            question="How do I investigate an FX booking timeout?",
        )

    async def test_successful_rag_answer(self):
        response = await self.chain.ask(self.request)

        self.assertEqual(response.status, "ANSWERED")
        self.assertTrue(response.llm_used)
        self.assertFalse(response.verified_live_data)
        self.assertFalse(response.actions_executed)
        self.assertEqual(len(response.sources), 1)
        self.assertEqual(response.sources[0].source_id, "S1")
        self.assertEqual(response.sources[0].chunk_id, self.document.id)
        self.assertEqual(response.sources[0].excerpt, self.document.page_content)
        self.assertEqual(response.retrieval.candidate_count, 1)
        self.assertEqual(response.retrieval.matched_count, 1)
        self.assertEqual(response.retrieval.context_source_count, 1)
        self.assertEqual(response.usage.input_tokens, 120)
        self.assertEqual(response.usage.output_tokens, 30)
        self.assertEqual(response.usage.total_tokens, 150)
        self.assertIn("Verify original FX booking status. [S1]", response.answer)
        self.assertIn(self.chain.ADVISORY_NOTICE, response.answer)

        self.model_call.assert_awaited_once()
        self.chat_model.with_structured_output.assert_called_once_with(
            build_grounded_answer_schema(("S1",)),
            method="json_schema",
            include_raw=True,
        )
        self.store.similarity_search_with_score.assert_awaited_once_with(
            query=self.request.question,
            top_k=self.request.top_k,
        )

    async def test_dynamic_schema_uses_current_context(self):
        self.chat_model.with_structured_output.assert_not_called()

        await self.chain.ask(self.request)
        first_schema = (
            self.chat_model.with_structured_output.call_args.args[0]
        )

        self.store.similarity_search_with_score.return_value = [
            (self.document, 0.1),
            (create_document(1, "Capture the incident identifier."), 0.2),
        ]
        second_answer = build_grounded_answer_schema(("S1", "S2")).model_validate({
            "status": "ANSWERED",
            "statements": [
                {"source_id": "S2", "text": "Capture the incident identifier."},
            ],
        })
        self.model_call.return_value = create_model_output(second_answer)

        response = await self.chain.ask(self.request)
        second_schema = (
            self.chat_model.with_structured_output.call_args.args[0]
        )

        self.assertIsNot(first_schema, second_schema)
        with self.assertRaises(ValidationError):
            first_schema.model_validate(second_answer.model_dump())
        self.assertEqual(
            second_schema.model_validate(second_answer.model_dump()).statements[0].source_id,
            "S2",
        )
        self.assertEqual([s.source_id for s in response.sources], ["S2"])
        self.assertEqual(self.chat_model.with_structured_output.call_count, 2)

    async def test_schema_excludes_omitted_context_sources(self):
        self.store.similarity_search_with_score.return_value = [
            (self.document, 0.1),
            (create_document(1), 0.2),
        ]
        chain = RAGChain(
            vector_store=self.store,
            chat_model=self.chat_model,
            context_builder=RAGContextBuilder(max_sources=1),
        )

        response = await chain.ask(self.request)
        self.assertEqual(response.retrieval.matched_count, 2)
        self.assertEqual(response.retrieval.omitted_count, 1)
        self.chat_model.with_structured_output.assert_called_once_with(
            build_grounded_answer_schema(("S1",)),
            method="json_schema",
            include_raw=True,
        )

    async def test_prompt_contains_question_and_context(self):
        await self.chain.ask(self.request)

        prompt_value = self.model_call.await_args.args[0]
        messages = prompt_value.to_messages()
        self.assertEqual(len(messages), 2)
        human_message = messages[1].content
        self.assertIn(self.request.question, human_message)
        self.assertIn(self.document.page_content, human_message)
        self.assertIn('"source_id":"S1"', human_message)
        self.assertIn("Allowed source IDs: S1", human_message)

    async def test_metadata_filter_forwarded(self):
        metadata_filter = RunbookMetadataFilter(
            document_id="fx-timeout-runbook",
        )
        request = RAGRequest(
            question=self.request.question,
            metadata_filter=metadata_filter,
        )

        response = await self.chain.ask(request)

        self.assertEqual(response.status, "ANSWERED")
        self.store.similarity_search_with_score.assert_awaited_once_with(
            query=request.question,
            top_k=request.top_k,
            metadata_filter=metadata_filter,
        )

    async def test_no_documents_skips_llm(self):
        self.store.similarity_search_with_score.return_value = []

        response = await self.chain.ask(self.request)

        self.assertEqual(response.status, "INSUFFICIENT_CONTEXT")
        self.assertFalse(response.llm_used)
        self.assertIsNone(response.usage)
        self.assertEqual(response.sources, [])
        self.model_call.assert_not_awaited()
        self.chat_model.with_structured_output.assert_not_called()

    async def test_low_similarity_skips_llm(self):
        self.store.similarity_search_with_score.return_value = [
            (self.document, 0.9),
        ]

        response = await self.chain.ask(self.request)

        self.assertEqual(response.status, "INSUFFICIENT_CONTEXT")
        self.assertEqual(response.retrieval.candidate_count, 1)
        self.assertEqual(response.retrieval.rejected_count, 1)
        self.assertFalse(response.llm_used)
        self.model_call.assert_not_awaited()
        self.chat_model.with_structured_output.assert_not_called()

    async def test_context_budget_skips_llm(self):
        chain = RAGChain(
            vector_store=self.store,
            chat_model=self.chat_model,
            context_builder=RAGContextBuilder(max_context_chars=2),
        )

        response = await chain.ask(self.request)

        self.assertEqual(response.retrieval.matched_count, 1)
        self.assertEqual(response.retrieval.omitted_count, 1)
        self.assertEqual(response.retrieval.context_source_count, 0)
        self.assertFalse(response.llm_used)
        self.model_call.assert_not_awaited()
        self.chat_model.with_structured_output.assert_not_called()

    async def test_llm_insufficient_context(self):
        answer = GroundedRAGAnswer(
            status="INSUFFICIENT_CONTEXT",
            statements=[],
        )
        self.model_call.return_value = create_model_output(answer)

        response = await self.chain.ask(self.request)

        self.assertEqual(response.status, "INSUFFICIENT_CONTEXT")
        self.assertTrue(response.llm_used)
        self.assertEqual(response.sources, [])
        self.assertEqual(response.answer, self.chain.INSUFFICIENT_CONTEXT_MESSAGE)
        self.assertIsNotNone(response.usage)

    async def test_fabricated_citation_rejected(self):
        # The general base schema accepts the label's syntax, but the
        # request-specific schema must reject this nonexistent source ID.
        answer = GroundedRAGAnswer(
            status="ANSWERED",
            statements=[
                GroundedStatement(source_id="S174", text="Verify status."),
            ],
        )
        self.model_call.return_value = create_model_output(answer)

        with self.assertRaisesRegex(
            RAGGenerationError, "grounded output failed validation",
        ):
            await self.chain.ask(self.request)

        self.model_call.assert_awaited_once()

    async def test_inline_citation_rejected_on_revalidation(self):
        # Bypass Pydantic's first validation to simulate an invalid
        # object reaching the application boundary.
        statement = GroundedStatement.model_construct(
            source_id="S1",
            text="Verify status [S2].",
        )
        answer = GroundedRAGAnswer.model_construct(
            status="ANSWERED",
            statements=[statement],
        )
        self.model_call.return_value = create_model_output(answer)

        with self.assertRaisesRegex(
            RAGGenerationError, "grounded output failed validation",
        ):
            await self.chain.ask(self.request)

    async def test_legacy_answer_contract_rejected(self):
        self.model_call.return_value = create_model_output(RAGAnswer(
            status="ANSWERED",
            answer="Verify status. [S1]",
            citation_ids=["S1"],
        ))

        with self.assertRaisesRegex(
            RAGGenerationError, "valid GroundedRAGAnswer",
        ):
            await self.chain.ask(self.request)

    def test_citation_mismatch_rejected_by_final_validator(self):
        context = RAGContextBuilder().build(
            create_retrieval_result([self.document]),
        )
        # Bypass the response schema to test the defence-in-depth validator.
        answer = RAGAnswer.model_construct(
            status="ANSWERED",
            answer="Verify status. [S1]",
            citation_ids=["S2"],
        )

        with self.assertRaisesRegex(
            RAGGenerationError, "Inline citations do not match",
        ):
            self.chain._resolve_citations(answer, context)

    async def test_repeated_citation_resolves_once(self):
        answer = GroundedRAGAnswer(
            status="ANSWERED",
            statements=[
                GroundedStatement(source_id="S1", text="Verify status."),
                GroundedStatement(source_id="S1", text="Capture details."),
            ],
        )
        self.model_call.return_value = create_model_output(answer)

        response = await self.chain.ask(self.request)

        self.assertEqual(response.answer.count("[S1]"), 2)
        self.assertEqual(len(response.sources), 1)
        self.assertEqual(response.sources[0].source_id, "S1")

    async def test_structured_output_failure(self):
        self.model_call.return_value = {
            "raw": AIMessage(content="Invalid JSON"),
            "parsed": None,
            "parsing_error": ValueError("Invalid structured output"),
        }

        with self.assertRaisesRegex(
            RAGGenerationError, "structured output validation failed",
        ):
            await self.chain.ask(self.request)

        # No repeated generation calls when output fails validation.
        self.model_call.assert_awaited_once()

    async def test_missing_parsed_output(self):
        self.model_call.return_value = {
            "raw": AIMessage(content="Unexpected output"),
            "parsed": None,
            "parsing_error": None,
        }

        with self.assertRaisesRegex(
            RAGGenerationError, "valid GroundedRAGAnswer",
        ):
            await self.chain.ask(self.request)

    async def test_missing_raw_message_rejected(self):
        self.model_call.return_value["raw"] = None

        with self.assertRaisesRegex(
            RAGGenerationError, "Missing or invalid raw AI message",
        ):
            await self.chain.ask(self.request)

    async def test_database_failure_propagates(self):
        self.store.similarity_search_with_score.side_effect = RuntimeError(
            "Database unavailable",
        )

        with self.assertRaisesRegex(RuntimeError, "Database unavailable"):
            await self.chain.ask(self.request)

        self.model_call.assert_not_awaited()
        self.chat_model.with_structured_output.assert_not_called()

    async def test_fx_retry_policy_with_evidence(self):

        policy_document = create_document(
            chunk_index=9,
            content=(
                "Automatic payment retries are not authorized by\n"
                "this runbook.\n\n"
                "Verify the original payment state.\n"
                "Verify the FX booking state.\n"
                "Reconcile both states.\n"
                "Check existing idempotency records.\n"
                "A successful FX booking does not independently\n"
                "authorize retrying the original payment."
            ),
        )

        self.store.similarity_search_with_score.return_value = [
            (policy_document, 0.1),
        ]

        response = await self.chain.ask(
            RAGRequest(
                question=(
                    "Can I retry a payment immediately "
                    "after an FX booking timeout?"
                )
            )
        )

        self.assertEqual(response.status, "ANSWERED")
        self.assertFalse(response.llm_used)
        self.assertIsNone(response.usage)
        self.assertFalse(response.verified_live_data)
        self.assertFalse(response.actions_executed)
        self.assertIn("Do not retry immediately", response.answer)
        self.assertIn("Verify the original payment state.", response.answer)
        self.assertIn("Verify the FX booking state.", response.answer)
        self.assertIn("Check existing idempotency records.", response.answer)
        self.assertIn("[S1]", response.answer)
        self.assertNotIn("Verify quote validity where applicable.", response.answer)
        self.assertEqual(len(response.sources), 1)
        self.assertEqual(response.sources[0].source_id, "S1")
        self.assertEqual(response.sources[0].chunk_id, policy_document.id)
        self.assertEqual(response.sources[0].excerpt, policy_document.page_content)
        self.model_call.assert_not_awaited()
        self.chat_model.with_structured_output.assert_not_called()

    async def test_fx_retry_policy_without_evidence(self):

        response = await self.chain.ask(
            RAGRequest(
                question="Can I retry after an FX timeout?"
            )
        )

        self.assertEqual(response.retrieval.context_source_count, 1)
        self.assertEqual(response.status, "INSUFFICIENT_CONTEXT")
        self.assertFalse(response.llm_used)
        self.assertIsNone(response.usage)
        self.assertEqual(response.sources, [])
        self.model_call.assert_not_awaited()
        self.chat_model.with_structured_output.assert_not_called()

    async def test_fx_retry_policy_wrong_document_identity(self):

        document = Document(
            id="other-runbook:9",
            page_content=(
                "Automatic payment retries are not authorized by this runbook."
            ),
            metadata={
                "chunk_id": "other-runbook:9",
                "document_id": "other-runbook",
                "source": "other-runbook.txt",
                "chunk_index": 9,
                "document_type": "runbook",
            },
        )

        self.store.similarity_search_with_score.return_value = [
            (document, 0.1),
        ]

        response = await self.chain.ask(
            RAGRequest(
                question="Can I retry after an FX timeout?"
            )
        )

        self.assertEqual(response.retrieval.context_source_count, 1)
        self.assertEqual(response.status, "INSUFFICIENT_CONTEXT")
        self.assertFalse(response.llm_used)
        self.assertIsNone(response.usage)
        self.assertEqual(response.sources, [])
        self.model_call.assert_not_awaited()
        self.chat_model.with_structured_output.assert_not_called()


if __name__ == "__main__":
    unittest.main()
