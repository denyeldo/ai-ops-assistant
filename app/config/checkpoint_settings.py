"""Configuration for PostgreSQL-backed LangGraph checkpoints."""

from functools import lru_cache
from urllib.parse import urlsplit

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class CheckpointSettings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CHECKPOINT_",
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    database_url: SecretStr

    pool_min_size: int = Field(
        default=1,
        ge=1,
        le=20,
    )

    pool_max_size: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    pool_timeout: float = Field(
        default=30.0,
        gt=0,
        le=120,
        allow_inf_nan=False,
    )

    @field_validator("database_url")
    @classmethod
    def validate_database_url(
        cls,
        value: SecretStr,
    ) -> SecretStr:

        url = value.get_secret_value()

        if any(character.isspace() for character in url):
            raise ValueError(
                "Database URL must not contain unescaped whitespace"
            )

        try:

            parts = urlsplit(url)
            port = parts.port

        except ValueError:

            raise ValueError(
                "Invalid PostgreSQL checkpoint database URL"
            ) from None

        if parts.scheme not in {"postgresql", "postgres"}:

            raise ValueError(
                "Use a PostgreSQL URL, not a SQLAlchemy driver URL"
            )

        if (
            not parts.hostname
            or not parts.username
            or not parts.path.strip("/")
            or parts.fragment
            or port == 0
        ):

            raise ValueError(
                "Database URL must contain a host, user and database; "
                "URL-encode special characters in credentials"
            )

        return value

    @model_validator(mode="after")
    def validate_pool_sizes(self) -> "CheckpointSettings":

        if self.pool_min_size > self.pool_max_size:

            raise ValueError(
                "pool_min_size cannot exceed pool_max_size"
            )

        return self


@lru_cache(maxsize=1)
def get_checkpoint_settings() -> CheckpointSettings:

    return CheckpointSettings()