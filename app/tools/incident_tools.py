from copy import deepcopy

from langchain_core.tools import tool

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from app.schemas.chat import IncidentEnvironment


class ServiceLookupInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    service_name: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[a-z][a-z0-9-]*$",
        description=(
            "Name of the application service"
        ),
    )

    environment: IncidentEnvironment = Field(
        description=(
            "Environment to investigate"
        ),
    )


class RecentErrorsInput(ServiceLookupInput):

    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description=(
            "Maximum number of error records"
        ),
    )


SERVICE_HEALTH = {

    ("production", "payment-service"): {
        "status": "DEGRADED",
        "latency_ms": 2400,
        "error_rate_percent": 12.5,
    },

    ("production", "fx-service"): {
        "status": "DEGRADED",
        "latency_ms": 3500,
        "error_rate_percent": 18.0,
    },

    ("production", "account-service"): {
        "status": "HEALTHY",
        "latency_ms": 120,
        "error_rate_percent": 0.1,
    },
}


RECENT_ERRORS = {

    ("production", "payment-service"): [

        {
            "error_code": "DOWNSTREAM_TIMEOUT",
            "message": "FX service request timed out",
        },

        {
            "error_code": "DEPENDENCY_FAILURE",
            "message": "Unable to complete FX lookup",
        },
    ],

    ("production", "fx-service"): [

        {
            "error_code": "UPSTREAM_TIMEOUT",
            "message": "Rate provider request timed out",
        },
    ],

    ("production", "account-service"): [],
}


@tool(args_schema=ServiceLookupInput)
def get_service_health(
    service_name: str,
    environment: IncidentEnvironment,
) -> dict:
    """
    Retrieve simulated health metrics for a service
    in the requested environment.

    This is a read-only tool and does not access
    live production systems.
    """

    key = (
        environment,
        service_name,
    )

    health = SERVICE_HEALTH.get(
        key
    )

    return {
        "service_name": service_name,
        "environment": environment,
        "lookup_status": (
            "FOUND"
            if health is not None
            else "NOT_FOUND"
        ),
        "data_source": "SIMULATED",
        "verified_live_data": False,
        "data": deepcopy(health),
    }


@tool(args_schema=RecentErrorsInput)
def get_recent_errors(
    service_name: str,
    environment: IncidentEnvironment,
    limit: int = 5,
) -> dict:
    """
    Retrieve simulated application error records
    for a service in the requested environment.

    This is a read-only tool and does not access
    live application logs.
    """

    key = (
        environment,
        service_name,
    )

    errors = RECENT_ERRORS.get(
        key
    )

    return {
        "service_name": service_name,
        "environment": environment,
        "lookup_status": (
            "FOUND"
            if errors is not None
            else "NOT_FOUND"
        ),
        "data_source": "SIMULATED",
        "verified_live_data": False,
        "error_count": (
            min(len(errors), limit)
            if errors is not None
            else None
        ),
        "errors": (
            deepcopy(errors[:limit])
            if errors is not None
            else None
        ),
    }


INCIDENT_TOOLS = [
    get_service_health,
    get_recent_errors,
]
