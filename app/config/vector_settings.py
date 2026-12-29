from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class VectorSettings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env.pgvector",
        env_file_encoding="utf-8",
        env_prefix="PGVECTOR_",
        case_sensitive=False,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    host: str = Field(
        min_length=1,
    )

    port: int = Field(
        ge=1,
        le=65535,
    )

    database: str = Field(
        min_length=1,
    )

    user: str = Field(
        min_length=1,
    )

    password: SecretStr = Field(
        min_length=1,
    )

    schema_name: str = Field(
        default="public",
        validation_alias="PGVECTOR_SCHEMA",
        pattern=r"^[a-z_][a-z0-9_]{0,62}$",
    )

    table: str = Field(
        default="runbook_chunks",
        pattern=r"^[a-z_][a-z0-9_]{0,62}$",
    )

    pool_size: int = Field(
        default=5,
        ge=1,
        le=50,
    )

    max_overflow: int = Field(
        default=5,
        ge=0,
        le=50,
    )

    @field_validator("password")
    @classmethod
    def validate_password(
        cls,
        value: SecretStr,
    ) -> SecretStr:

        password = value.get_secret_value()

        if not password.strip():
            raise ValueError(
                "PostgreSQL password cannot be empty"
            )

        if password == "REPLACE_WITH_YOUR_PASSWORD":
            raise ValueError(
                "Configure the PostgreSQL password"
            )

        return value

    @property
    def database_url(self) -> URL:

        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.user,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=self.database,
        )


@lru_cache(maxsize=1)
def get_vector_settings() -> VectorSettings:

    return VectorSettings()
