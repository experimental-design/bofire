"""Data written by earlier BoFire releases keeps loading.

`schema_dumps/v<N>/` holds dumps frozen at schema version N by `freeze_schema_dumps.py`;
they must never be edited. Version 0 holds dumps written before data models were
versioned, frozen at commit f6b72291.
"""

import json
import typing
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter

from bofire.data_models.api import (
    AnyConstraint,
    AnyFeature,
    AnyObjective,
    Constraints,
    Domain,
    EngineeredFeatures,
    Inputs,
    Outputs,
)
from bofire.data_models.base import SCHEMA_VERSION, VersionedModel
from bofire.data_models.features.api import ContinuousInput


DUMPS = Path(__file__).parent / "schema_dumps"

ADAPTERS = {
    "features": TypeAdapter(AnyFeature),
    "objectives": TypeAdapter(AnyObjective),
    "constraints": TypeAdapter(AnyConstraint),
    "domains": TypeAdapter(Domain),
    "inputs": TypeAdapter(Inputs),
    "outputs": TypeAdapter(Outputs),
    "constraints_containers": TypeAdapter(Constraints),
    "engineered_features": TypeAdapter(EngineeredFeatures),
}


def _versions():
    return sorted(int(p.name[1:]) for p in DUMPS.glob("v*") if p.is_dir())


def _dumps():
    for version in _versions():
        for path in sorted((DUMPS / f"v{version}").glob("*.json")):
            for i, dump in enumerate(json.loads(path.read_text())):
                yield pytest.param(path.stem, dump, id=f"v{version}-{path.stem}-{i}")


def _strip_schema_version(data):
    if isinstance(data, dict):
        return {
            k: _strip_schema_version(v)
            for k, v in data.items()
            if k != "schema_version"
        }
    if isinstance(data, list):
        return [_strip_schema_version(v) for v in data]
    return data


def _versioned_models(obj: BaseModel):
    if isinstance(obj, VersionedModel):
        yield obj
    for name in type(obj).model_fields:
        values = getattr(obj, name)
        for value in values if isinstance(values, (list, tuple)) else [values]:
            if isinstance(value, BaseModel):
                yield from _versioned_models(value)


@pytest.mark.parametrize("version", _versions())
def test_dumps_cover_every_family(version):
    assert {p.stem for p in (DUMPS / f"v{version}").glob("*.json")} == set(ADAPTERS)


def test_unversioned_dumps_are_frozen():
    assert 0 in _versions()


@pytest.mark.parametrize("family, dump", _dumps())
def test_dump_loads_at_current_version(family, dump):
    obj = ADAPTERS[family].validate_python(dump)

    versions = {type(m).__name__: m.schema_version for m in _versioned_models(obj)}
    assert set(versions.values()) == {SCHEMA_VERSION}
    # no migration has changed the shape of any dump yet; once one does, compare the
    # affected dumps with their expected upgraded form instead
    assert _strip_schema_version(obj.model_dump(mode="json")) == _strip_schema_version(
        dump
    )


def test_construction_sets_current_version():
    assert ContinuousInput(key="x", bounds=(0, 1)).schema_version == SCHEMA_VERSION


def test_unversioned_data_is_migrated_from_v0(monkeypatch):
    calls = []
    original = ContinuousInput.migrate_schema.__func__

    def record(cls, data, from_version):
        calls.append(from_version)
        return original(cls, data, from_version)

    monkeypatch.setattr(ContinuousInput, "migrate_schema", classmethod(record))
    feature = {"type": "ContinuousInput", "key": "x", "bounds": [0, 1]}

    Domain.model_validate({"inputs": {"features": [feature]}})
    assert calls == list(range(SCHEMA_VERSION))

    calls.clear()
    Domain.model_validate(
        {"inputs": {"features": [{**feature, "schema_version": SCHEMA_VERSION}]}}
    )
    assert calls == []


@pytest.mark.parametrize("version", [SCHEMA_VERSION + 1, -1, "1", True])
def test_invalid_schema_version_is_rejected(version):
    with pytest.raises(ValueError, match="schema_version"):
        Domain.model_validate({"schema_version": version})


def _reachable_models(tp, seen: set):
    if isinstance(tp, typing.TypeVar):
        if tp.__bound__ is not None:
            _reachable_models(tp.__bound__, seen)
        return
    if typing.get_origin(tp) is not None:
        for arg in typing.get_args(tp):
            _reachable_models(arg, seen)
        return
    if isinstance(tp, type) and issubclass(tp, BaseModel) and tp not in seen:
        seen.add(tp)
        for sub in tp.__subclasses__():
            _reachable_models(sub, seen)
        for field in tp.model_fields.values():
            _reachable_models(field.annotation, seen)


def test_every_model_a_domain_contains_is_versioned():
    seen: set = set()
    _reachable_models(Domain, seen)
    unversioned = sorted(c.__name__ for c in seen if not issubclass(c, VersionedModel))
    assert unversioned == []
