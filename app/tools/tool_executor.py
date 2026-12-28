from dataclasses import (
    asdict,
    dataclass,
)

from time import perf_counter

from typing import (
    Any,
    Literal,
)

from pydantic import ValidationError

from app.schemas.chat import ChatRequest

from app.tools.incident_tools import INCIDENT_TOOLS


ToolExecutionStatus = Literal[
    "SUCCESS",
    "REJECTED",
    "ERROR",
]


@dataclass(frozen=True)
class ToolExecutionResult:

    tool_name: str

    status: ToolExecutionStatus

    latency_ms: float

    data: dict[str, Any] | None = None

    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:

        return asdict(self)


class ToolExecutor:

    SERVICE_DEPENDENCIES = {
        "payment-service": frozenset(
            {
                "fx-service",
            }
        ),
    }

    def __init__(self):

        self.tool_registry = {
            tool.name: tool
            for tool in INCIDENT_TOOLS
        }

    def available_tools(self) -> list[str]:

        return list(
            self.tool_registry.keys()
        )

    def is_within_scope(
        self,
        request: ChatRequest,
        arguments: dict[str, Any],
    ) -> bool:

        if (
            request.service_name is None
            or request.environment is None
        ):

            return False

        requested_service = arguments.get(
            "service_name"
        )

        requested_environment = arguments.get(
            "environment"
        )

        if requested_environment != request.environment:

            return False

        allowed_services = {
            request.service_name
        }

        allowed_services.update(
            self.SERVICE_DEPENDENCIES.get(
                request.service_name,
                frozenset(),
            )
        )

        return requested_service in allowed_services

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        request: ChatRequest,
    ) -> ToolExecutionResult:

        start_time = perf_counter()

        def finish(
            status: ToolExecutionStatus,
            data: dict[str, Any] | None = None,
            error_code: str | None = None,
        ) -> ToolExecutionResult:

            latency_ms = round(
                (perf_counter() - start_time) * 1000,
                2,
            )

            return ToolExecutionResult(
                tool_name=tool_name,
                status=status,
                latency_ms=latency_ms,
                data=data,
                error_code=error_code,
            )

        selected_tool = self.tool_registry.get(
            tool_name
        )

        if selected_tool is None:

            return finish(
                status="REJECTED",
                error_code="UNKNOWN_TOOL",
            )

        if not isinstance(arguments, dict):

            return finish(
                status="REJECTED",
                error_code="INVALID_ARGUMENTS",
            )

        try:

            validated_arguments = (
                selected_tool.args_schema.model_validate(
                    arguments
                )
            )

            validated_data = (
                validated_arguments.model_dump(
                    mode="python"
                )
            )

        except ValidationError:

            return finish(
                status="REJECTED",
                error_code="INVALID_ARGUMENTS",
            )

        if (
            request.service_name is None
            or request.environment is None
        ):

            return finish(
                status="REJECTED",
                error_code="SCOPE_NOT_AVAILABLE",
            )

        if not self.is_within_scope(
            request,
            validated_data,
        ):

            return finish(
                status="REJECTED",
                error_code="SCOPE_VIOLATION",
            )

        try:

            result = await selected_tool.ainvoke(
                validated_data
            )

            if not isinstance(result, dict):

                return finish(
                    status="ERROR",
                    error_code="INVALID_TOOL_RESPONSE",
                )

            if (
                result.get("data_source") != "SIMULATED"
                or result.get("verified_live_data") is not False
            ):

                return finish(
                    status="ERROR",
                    error_code="INVALID_TOOL_RESPONSE",
                )

            return finish(
                status="SUCCESS",
                data=result,
            )

        except Exception:

            return finish(
                status="ERROR",
                error_code="TOOL_EXECUTION_FAILED",
            )
