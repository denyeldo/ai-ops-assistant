"""Lesson 9.7.7: two-phase HTTP smoke test for the local approval demo.

Run from the project root with the virtual environment activated:

    python scripts/test_approval_workflow.py prepare
    # Stop and restart Uvicorn manually, with the demo enabled.
    python scripts/test_approval_workflow.py verify

Use synthetic incident data only. This test submits simulated advisory
decisions; it does not authenticate a reviewer or execute any real action.
The state file contains identifiers and hashes, not proposal text.
"""

import argparse
import hashlib
import json
import os
import sys

from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx


PREFIX = "/api/v1/approval-investigations"
LEGACY_PREFIX = "/api/v1/investigations"
DEFAULT_STATE = Path.home() / ".aiops-lesson977-state.json"

STATUS_FIELDS = {
    "thread_id", "checkpoint_id", "status", "approval_id",
    "approval_status", "evidence_status", "released_guidance",
    "pending_nodes", "created_at", "verified_live_data",
    "actions_executed",
}

TEST_INPUT = {
    "question": "Investigate an FX booking timeout",
    "service_name": "payment-service",
    "environment": "production",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def digest(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_uuid(value: str) -> None:
    require(str(UUID(value)) == value, "Invalid or noncanonical UUID")


def advisory_only(value: dict) -> None:
    require(value["verified_live_data"] is False, "Live data was claimed")
    require(value["actions_executed"] is False, "Action execution was claimed")


class ApprovalWorkflowTest:

    def __init__(self, client: httpx.Client):
        self.client = client

    def request(
        self,
        method: str,
        path: str,
        expected_status: int,
        *,
        payload: dict | None = None,
        error_code: str | None = None,
        no_store: bool = True,
    ) -> tuple[dict, httpx.Response]:
        response = self.client.request(method, path, json=payload)

        require(
            response.status_code == expected_status,
            f"{method} {path}: expected HTTP {expected_status}, "
            f"received HTTP {response.status_code}",
        )

        if no_store:
            directives = response.headers.get("Cache-Control", "").lower()
            require(
                "no-store" in {part.strip() for part in directives.split(",")},
                "Missing Cache-Control: no-store",
            )

        data = response.json()
        require(isinstance(data, dict), "Expected a JSON object")

        if error_code:
            require(
                data.get("detail", {}).get("error_code") == error_code,
                f"Expected error code {error_code}",
            )

        return data, response

    def status(self, thread_id: str) -> dict:
        value, _ = self.request("GET", f"{PREFIX}/{thread_id}", 200)
        require(set(value) == STATUS_FIELDS, "Unexpected general-status fields")
        require(value["thread_id"] == thread_id, "Wrong thread ID")
        advisory_only(value)
        return value

    def review(self, thread_id: str) -> dict:
        value, _ = self.request("GET", f"{PREFIX}/{thread_id}/approval", 200)
        advisory_only(value)
        advisory_only(value["request"])
        require(value["request"]["thread_id"] == thread_id, "Wrong review thread")
        require(
            value["request"]["approval_scope"] == "ADVISORY_GUIDANCE_ONLY",
            "Unexpected approval scope",
        )
        return value

    def start(self) -> str:
        value, response = self.request(
            "POST", PREFIX, 201, payload=TEST_INPUT
        )
        thread_id = value["thread_id"]
        verify_uuid(thread_id)
        print(f"Created test thread: {thread_id}", flush=True)
        require(
            response.headers.get("Location") == f"{PREFIX}/{thread_id}",
            "Incorrect Location header",
        )
        require(self.status(thread_id) == value, "Start/status mismatch")
        return thread_id

    def pending(self, thread_id: str) -> tuple[dict, dict]:
        value = self.status(thread_id)
        review = self.review(thread_id)
        request = review["request"]

        verify_uuid(value["approval_id"])
        require(bool(value["checkpoint_id"]), "Missing checkpoint ID")
        require(value["status"] == "WAITING_FOR_INPUT", "Not interrupted")
        require(value["approval_status"] == "PENDING", "Not pending")
        require(value["pending_nodes"] == ["await_human_approval"], "Wrong node")
        require(value["released_guidance"] is None, "Unapproved guidance released")
        require(review["status"] == "PENDING", "Review not pending")
        require(review["decision_record"] is None, "Premature decision record")
        require(review["released_guidance"] is None, "Premature guidance release")
        require(request["approval_id"] == value["approval_id"], "Approval ID mismatch")
        require(request["evidence_status"] == value["evidence_status"], "Evidence mismatch")
        require(bool(request["proposed_guidance"].strip()), "Proposal missing")
        require(
            datetime.fromisoformat(request["requested_at"].replace("Z", "+00:00"))
            .utcoffset() is not None,
            "Request time has no timezone",
        )

        return value, review

    def fingerprint(self, thread_id: str) -> dict:
        value, review = self.pending(thread_id)
        return {
            "thread_id": thread_id,
            "approval_id": value["approval_id"],
            "checkpoint_id": value["checkpoint_id"],
            "status_hash": digest(value),
            "review_hash": digest(review),
        }

    def decision(
        self, thread_id: str, approval_id: str, choice: str
    ) -> dict:
        return {
            "approval_id": approval_id,
            "decision": choice,
            "reviewer_label": "lesson977-local-test",
            "reason": "Synthetic workflow test; advisory guidance only.",
        }

    def reject_invalid(
        self, thread_id: str, payload: dict, status: int, code: str
    ) -> None:
        before = self.fingerprint(thread_id)
        self.request(
            "POST", f"{PREFIX}/{thread_id}/decision", status,
            payload=payload, error_code=code,
        )
        require(self.fingerprint(thread_id) == before, "Invalid request changed state")

    def complete(self, thread_id: str, choice: str) -> None:
        previous, original_review = self.pending(thread_id)
        original_request = original_review["request"]

        payload = self.decision(thread_id, previous["approval_id"], choice)

        value, _ = self.request(
            "POST", f"{PREFIX}/{thread_id}/decision", 200, payload=payload
        )
        final = self.status(thread_id)
        review = self.review(thread_id)
        terminal_status = "APPROVED" if choice == "APPROVE" else "REJECTED"
        expected_guidance = (
            original_request["proposed_guidance"] if choice == "APPROVE" else None
        )

        require(value == final, "Decision/status mismatch")
        require(final["status"] == "COMPLETED", "Workflow did not complete")
        require(final["approval_status"] == terminal_status, "Wrong decision status")
        require(final["approval_id"] == previous["approval_id"], "Approval ID changed")
        require(final["checkpoint_id"] != previous["checkpoint_id"], "Checkpoint did not advance")
        require(final["pending_nodes"] == [], "Nodes remain pending")
        require(final["released_guidance"] == expected_guidance, "Wrong released guidance")
        require(review["request"] == original_request, "Reviewed proposal changed")
        require(review["status"] == terminal_status, "Wrong audit status")
        require(review["released_guidance"] == expected_guidance, "Wrong audit guidance")

        record = review["decision_record"]
        require(record["thread_id"] == thread_id, "Decision thread mismatch")
        for key, expected in payload.items():
            require(record[key] == expected, f"Decision field mismatch: {key}")
        require(record["reviewer_identity_verified"] is False, "Reviewer identity claimed verified")

        requested_at = datetime.fromisoformat(original_request["requested_at"].replace("Z", "+00:00"))
        decided_at = datetime.fromisoformat(record["decided_at"].replace("Z", "+00:00"))
        require(decided_at.utcoffset() is not None, "Decision time has no timezone")
        require(decided_at >= requested_at, "Invalid decision time")

        self.request(
            "POST", f"{PREFIX}/{thread_id}/decision", 409,
            payload=payload, error_code="APPROVAL_CONFLICT",
        )
        require(self.status(thread_id) == final, "Duplicate decision changed checkpoint")
        require(self.review(thread_id) == review, "Duplicate decision changed audit record")


def prepare(
    test: ApprovalWorkflowTest, state_file: Path, port: int,
    existing_start: Path | None,
) -> None:
    if state_file.exists() or state_file.is_symlink():
        raise FileExistsError(f"State file already exists: {state_file}")

    if existing_start is not None:
        with existing_start.open(encoding="utf-8") as file:
            thread_id = json.load(file)["thread_id"]
        verify_uuid(thread_id)
        print(f"Using existing thread: {thread_id}", flush=True)
    else:
        thread_id = test.start()

    approval = test.fingerprint(thread_id)
    rejection = test.fingerprint(test.start())

    require(approval["thread_id"] != rejection["thread_id"], "Duplicate threads")
    require(approval["approval_id"] != rejection["approval_id"], "Duplicate approval IDs")

    manifest = {
        "version": 1,
        "port": port,
        "approval": approval,
        "rejection": rejection,
    }

    # Exclusive creation: never overwrite a previous test's recovery data.
    fd = os.open(state_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")

    print("[PASS] Both investigations interrupted; no guidance released")
    print(f"Checkpoint fingerprints saved: {state_file}")
    print("Stop and restart the server manually, then run the verify phase.")


def verify(test: ApprovalWorkflowTest, state_file: Path, port: int) -> None:
    with state_file.open(encoding="utf-8") as file:
        manifest = json.load(file)

    require(manifest["version"] == 1, "Unsupported state file version")
    require(manifest["port"] == port, "Use the same port as the prepare phase")

    for name in ("approval", "rejection"):
        saved = manifest[name]
        verify_uuid(saved["thread_id"])
        require(
            test.fingerprint(saved["thread_id"]) == saved,
            f"{name}: persisted checkpoint or proposal changed",
        )

    print("[PASS] Both pending checkpoints and proposals recovered intact", flush=True)

    approved_thread = manifest["approval"]["thread_id"]
    rejected_thread = manifest["rejection"]["thread_id"]
    approval_id = manifest["approval"]["approval_id"]
    other_id = manifest["rejection"]["approval_id"]

    # Unknown IDs and cross-thread approval IDs must not advance the graph.
    test.reject_invalid(
        approved_thread, test.decision(approved_thread, str(uuid4()), "APPROVE"),
        409, "APPROVAL_CONFLICT",
    )
    print("[PASS] Unknown approval ID rejected")

    test.reject_invalid(
        approved_thread, test.decision(approved_thread, other_id, "APPROVE"),
        409, "APPROVAL_CONFLICT",
    )
    require(test.fingerprint(rejected_thread) == manifest["rejection"], "Other thread changed")
    print("[PASS] Cross-thread approval ID rejected")

    test.reject_invalid(
        approved_thread, test.decision(approved_thread, approval_id, "EXECUTE_PAYMENT"),
        422, "INVALID_APPROVAL_REQUEST",
    )
    print("[PASS] Unsupported action rejected")

    test.reject_invalid(
        approved_thread,
        {**test.decision(approved_thread, approval_id, "APPROVE"), "actions_executed": True},
        422, "INVALID_APPROVAL_REQUEST",
    )
    print("[PASS] Client cannot forge action-execution metadata")

    test.request(
        "GET", f"{PREFIX}/{uuid4()}", 404,
        error_code="APPROVAL_INVESTIGATION_NOT_FOUND",
    )
    print("[PASS] Unknown investigation rejected")

    test.request("GET", f"{LEGACY_PREFIX}/{approved_thread}", 404,
                 error_code="INVESTIGATION_NOT_FOUND")
    print("[PASS] Approval checkpoint isolated from legacy investigation API")

    test.complete(approved_thread, "APPROVE")
    print("[PASS] Approval released exact reviewed guidance; duplicate rejected")

    test.complete(rejected_thread, "REJECT")
    print("[PASS] Rejection withheld guidance; duplicate rejected")

    print("\nAll approval workflow integration checks passed.")
    print("Restart recovery is verified only if you actually restarted the server.")
    print(f"Retained state file: {state_file}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify"))
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--existing-start", type=Path,
                        help="JSON response from an existing pending start (prepare only)")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    if args.phase != "prepare" and args.existing_start:
        parser.error("--existing-start is supported only during prepare")

    state_file = args.state_file.expanduser()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}",
            timeout=300.0,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            test = ApprovalWorkflowTest(client)
            if args.phase == "prepare":
                prepare(test, state_file, args.port, args.existing_start)
            else:
                verify(test, state_file, args.port)
    except (AssertionError, OSError, ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Inspect saved workflow status before repeating any decision.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
