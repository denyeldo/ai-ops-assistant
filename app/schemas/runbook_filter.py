from pydantic import BaseModel, ConfigDict, Field


class RunbookMetadataFilter(BaseModel):
    """Exact-match criteria for stored runbook metadata."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
        frozen=True,
    )

    document_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )

    document_type: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    source: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
    )

    data_source: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )

    def to_metadata_filter(self) -> dict[str, str]:
        """Return non-null criteria with their stored metadata key names."""

        return self.model_dump(exclude_none=True)

    @property
    def has_filters(self) -> bool:
        """Indicate whether any metadata restriction was supplied."""

        return bool(self.to_metadata_filter())
