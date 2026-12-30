"""Request and response models for the admin ownership API.

The routes under ``/api/admin/ownership`` report which records have no owner
account id, and let an admin set one: in bulk for every record a name covers,
on one record, or by changing a record's owner outright.
"""

from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from ..egress_auth.fallback_key import is_fallback_shaped

# Asset types whose owner an admin can set.
WritableEntityType = Literal["server", "agent", "skill", "custom_entity", "virtual_server"]

# Asset types the report lists. Batch jobs expire, so they are listed only.
ReportEntityType = Literal[
    "server",
    "agent",
    "skill",
    "custom_entity",
    "virtual_server",
    "agent_batch_job",
]

OwnershipStateValue = Literal["verified", "legacy", "federated", "unowned"]

UserCheckValue = Literal["not_checked", "present", "missing", "unavailable"]

MAX_OWNER_ID_LENGTH: int = 512
MAX_OWNER_NAME_LENGTH: int = 320
MAX_OWNER_PROVIDER_LENGTH: int = 64
MAX_REASON_LENGTH: int = 500
EXAMPLE_OWNER_ID: str = "6f1c2b9e-0d7e-4f5a-9a51-2c1e3f7d8b10"


def _require_text(
    value: str,
    field_name: str,
) -> str:
    """Refuse an empty or whitespace-only value, and keep it exactly as sent."""
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")
    return value


class _OwnerIdentity(BaseModel):
    """The account an admin assigns as owner."""

    owner_id: str = Field(
        ...,
        min_length=1,
        max_length=MAX_OWNER_ID_LENGTH,
        description=(
            "The owner's identity-provider account id, as shown on their profile "
            "menu under 'Your account id'."
        ),
    )
    owner_provider: str | None = Field(
        default=None,
        max_length=MAX_OWNER_PROVIDER_LENGTH,
        description="Login provider that issued owner_id. Display only; never compared.",
    )

    @field_validator("owner_id")
    @classmethod
    def _owner_id_is_an_account_id(
        cls,
        value: str,
    ) -> str:
        """Refuse an empty id, and a ``name:`` key derived from a login name."""
        _require_text(value, "owner_id")
        if value != value.strip():
            raise ValueError("owner_id must not start or end with spaces")
        if is_fallback_shaped(value):
            raise ValueError("owner_id must be an account id, not a name: key")
        return value


class _Reason(BaseModel):
    """Why an admin changed ownership, kept in the audit record."""

    reason: str = Field(
        ...,
        min_length=1,
        max_length=MAX_REASON_LENGTH,
        description="Why the owner is set or changed. Stored in the audit record.",
    )

    @field_validator("reason")
    @classmethod
    def _reason_not_blank(
        cls,
        value: str,
    ) -> str:
        """Refuse a whitespace-only reason."""
        return _require_text(value, "reason")


class BulkOwnerRequest(_OwnerIdentity):
    """Set one account as owner of every legacy record a name covers."""

    owner_name: str = Field(
        ...,
        min_length=1,
        max_length=MAX_OWNER_NAME_LENGTH,
        description="The stored owner name, matched exactly.",
    )
    registered_before: datetime | None = Field(
        default=None,
        description=(
            "Only records registered before this time, with a timezone. Set it to "
            "when the current account was created whenever the name may have "
            "belonged to someone else before."
        ),
    )
    entity_types: list[WritableEntityType] | None = Field(
        default=None,
        min_length=1,
        description="Asset types to include. All of them when omitted.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "owner_name": "alice",
                "owner_id": EXAMPLE_OWNER_ID,
                "owner_provider": "keycloak",
                "registered_before": "2026-11-30T00:00:00Z",
                "entity_types": ["server", "agent", "skill", "custom_entity", "virtual_server"],
            }
        }
    )

    @field_validator("owner_name")
    @classmethod
    def _owner_name_not_blank(
        cls,
        value: str,
    ) -> str:
        """Refuse a whitespace-only name."""
        return _require_text(value, "owner_name")

    @field_validator("registered_before")
    @classmethod
    def _cutoff_has_timezone(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        """Refuse a cutoff without a timezone, which would be ambiguous."""
        if value is not None and value.tzinfo is None:
            raise ValueError("registered_before must include a timezone, such as Z")
        return value


class BulkApplyRequest(BulkOwnerRequest, _Reason):
    """The preview request plus the preview's digest and a reason."""

    digest: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="The digest the preview returned.",
    )


class SetOwnerIdRequest(_OwnerIdentity, _Reason):
    """Set the owner id of one record that has none, keeping its owner name."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "owner_id": EXAMPLE_OWNER_ID,
                "owner_provider": "keycloak",
                "reason": "Confirmed with the owner",
            }
        }
    )


class ChangeOwnerRequest(_OwnerIdentity, _Reason):
    """Give a record to another account."""

    owner_name: str = Field(
        ...,
        min_length=1,
        max_length=MAX_OWNER_NAME_LENGTH,
        description="The new owner's username, stored as the record's owner name.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "owner_id": EXAMPLE_OWNER_ID,
                "owner_provider": "keycloak",
                "owner_name": "bob",
                "reason": "Team transfer",
            }
        }
    )

    @field_validator("owner_name")
    @classmethod
    def _owner_name_not_blank(
        cls,
        value: str,
    ) -> str:
        """Refuse a whitespace-only name."""
        return _require_text(value, "owner_name")


class OwnershipReportRow(BaseModel):
    """One record in the ownership report."""

    entity_type: ReportEntityType
    path: str
    display_name: str | None = None
    owner_name: str | None = None
    owner_id: str | None = None
    owner_provider: str | None = None
    registered_at: datetime | None = None
    state: OwnershipStateValue
    risk_rank: int = Field(..., description="Order to confirm legacy owners in; lower first.")
    risk_reason: str
    user_check: UserCheckValue = "not_checked"
    is_enabled: bool | None = None


class OwnershipReport(BaseModel):
    """The ownership report: the mode, the counts and one page of records."""

    id_match_mode: str
    records_without_owner_id: int | None = Field(
        default=None,
        description="Records without an owner id across all types; None when counting failed.",
    )
    mode_note: str
    auth_provider: str
    user_check_provider_supported: bool
    notes: list[str] = Field(default_factory=list)
    total: int
    limit: int
    offset: int
    items: list[OwnershipReportRow]


class PreviewRecord(BaseModel):
    """One record a bulk request covers."""

    entity_type: WritableEntityType
    path: str
    registered_at: datetime | None = None


class BulkPreviewResponse(BaseModel):
    """What a bulk apply with the same request would write."""

    owner_name: str
    owner_id: str
    owner_provider: str | None = None
    registered_before: datetime | None = None
    records: list[PreviewRecord]
    excluded_newer: list[PreviewRecord]
    excluded_no_timestamp: list[PreviewRecord]
    digest: str
    warning: str


class BulkApplyRecordResult(BaseModel):
    """What bulk apply did to one record."""

    entity_type: WritableEntityType
    path: str
    result: Literal["applied", "skipped_changed"]


class BulkApplyResponse(BaseModel):
    """Per-record results of a bulk apply."""

    owner_name: str
    owner_provider: str | None = None
    applied: int
    skipped_changed: int
    results: list[BulkApplyRecordResult]


class OwnerUpdateResponse(BaseModel):
    """The owner fields of one record after an admin set them."""

    entity_type: WritableEntityType
    path: str
    owner_name: str | None = None
    owner_id: str
    owner_provider: str | None = None
    previous_owner_name: str | None = None
    previous_owner_id: str | None = None


class OwnedAsset(BaseModel):
    """A record a deleted user owned, listed in the delete-user response."""

    entity_type: WritableEntityType
    path: str
    display_name: str | None = None
    state: OwnershipStateValue
    owner_id: str | None = None
    is_enabled: bool | None = None
