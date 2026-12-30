from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import (
    AnyHttpUrl,
    Field,
    field_validator,
)

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    # -------------------------------------------------
    # Application configuration
    # -------------------------------------------------

    app_name: str = "AIOps Assistant"

    app_version: str = "1.0.0"

    app_env: Literal[
        "development",
        "test",
        "production",
    ] = "development"

    app_port: int = Field(
        default=8001,
        ge=1,
        le=65535,
    )

    # -------------------------------------------------
    # LLM configuration
    # -------------------------------------------------

    llm_provider: Literal["ollama"] = "ollama"

    llm_model: str = Field(
        min_length=1,
    )

    llm_base_url: AnyHttpUrl

    # -------------------------------------------------
    # Model parameters
    # -------------------------------------------------

    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    llm_timeout: float = Field(
        default=120,
        gt=0,
        le=600,
    )

    llm_num_predict: int = Field(
        default=1024,
        ge=1,
        le=8192,
    )

    # -------------------------------------------------
    # Configuration loading
    # -------------------------------------------------

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        str_strip_whitespace=True,
        frozen=True,
    )

    # -------------------------------------------------
    # Custom validation
    # -------------------------------------------------

    @field_validator("llm_base_url")
    @classmethod
    def validate_llm_base_url(
        cls,
        value: AnyHttpUrl,
    ) -> AnyHttpUrl:

        if value.path not in (
            None,
            "",
            "/",
        ):

            raise ValueError(
                "Ollama base URL must not contain "
                "an API path such as /v1 or /api"
            )

        if (
            value.query
            or value.fragment
            or value.username
            or value.password
        ):

            raise ValueError(
                "Ollama base URL must not contain "
                "credentials, query parameters or fragments"
            )

        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:

    return Settings()