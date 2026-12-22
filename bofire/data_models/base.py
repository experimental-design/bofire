from typing import Any

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict, Field, model_validator


SCHEMA_VERSION = 1
"""Current version of the serialized shape of the versioned data models.

Version 0 denotes data written before BoFire versioned its data models.
"""

_SCHEMA_VERSION_KEY = "schema_version"


class BaseModel(PydanticBaseModel):
    """Base of all BoFire data models: unknown fields are rejected, and assignments
    are validated like construction."""

    model_config = ConfigDict(
        validate_assignment=True,
        arbitrary_types_allowed=False,
        extra="forbid",
    )


class VersionedModel(BaseModel):
    """Data model whose serialized form carries the schema version it was written in.

    Loading data of an older version upgrades it to the current one, so that
    domains stored by earlier BoFire releases keep loading. Data without a version
    was written before versioning and loads as version 0; data of a newer version
    than this release knows is rejected.
    """

    schema_version: int = Field(
        default=0,
        description="Version of the serialized shape of this model. Constructing a "
        "model sets the current version; loaded data without one is treated as "
        "version 0 and upgraded.",
    )

    def __init__(self, /, **data: Any) -> None:
        data.setdefault(_SCHEMA_VERSION_KEY, SCHEMA_VERSION)
        super().__init__(**data)

    # Like pydantic's `RootModel.__init__`: without this marker, pydantic would also
    # route `model_validate` and nested validation through this `__init__`, and
    # unversioned data would be stamped with the current version instead of 0.
    __init__.__pydantic_base_init__ = True  # ty: ignore[missing-attribute]

    @model_validator(mode="before")
    @classmethod
    def validate_schema_version(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        version = data.get(_SCHEMA_VERSION_KEY, 0)
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(
                f"{_SCHEMA_VERSION_KEY} must be a non-negative integer, got "
                f"{version!r}."
            )
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"{cls.__name__} was written with {_SCHEMA_VERSION_KEY} {version}, but "
                f"this BoFire release supports up to {SCHEMA_VERSION}. Upgrade BoFire "
                "to load it."
            )
        data = dict(data)
        for from_version in range(version, SCHEMA_VERSION):
            data = cls.migrate_schema(data, from_version)
        data[_SCHEMA_VERSION_KEY] = SCHEMA_VERSION
        return data

    @classmethod
    def migrate_schema(cls, data: dict, from_version: int) -> dict:
        """Upgrade serialized data by one schema version.

        Overrides handle the steps that changed their class and delegate to
        `super()` first, so that changes of a base class apply to its subclasses.
        Data that already has the new shape must pass through unchanged, because
        clients may send it without a version.

        Args:
            data: Serialized data in the shape of `from_version`.
            from_version: Version to upgrade from, to `from_version + 1`.

        Returns:
            The data in the shape of `from_version + 1`.
        """
        return data


# the field name cannot reference the constant, so keep the two in sync
assert _SCHEMA_VERSION_KEY in VersionedModel.model_fields
