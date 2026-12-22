"""Freeze dumps of the current schema version for `test_schema_versions.py`.

Run before increasing `SCHEMA_VERSION`, from the repository root:

    python -m tests.bofire.data_models.serialization.freeze_schema_dumps

It writes `schema_dumps/v<SCHEMA_VERSION>/` and refuses to overwrite existing dumps.
"""

import json
import warnings
from pathlib import Path

from bofire.data_models.base import SCHEMA_VERSION
from bofire.data_models.constraints.api import (
    CategoricalExcludeConstraint,
    InterpointEqualityConstraint,
    LinearEqualityConstraint,
    LinearInequalityConstraint,
    NChooseKConstraint,
    NonlinearInequalityConstraint,
    ProductInequalityConstraint,
    SelectionCondition,
    ThresholdCondition,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import (
    CategoricalInput,
    CategoricalOutput,
    ContinuousInput,
    ContinuousOutput,
    DiscreteInput,
)
from bofire.data_models.features.descriptors import Descriptors
from bofire.data_models.objectives.api import (
    ConstrainedCategoricalObjective,
    MaximizeSigmoidObjective,
    MinimizeObjective,
)
from tests.bofire.data_models.specs import api as specs


DUMPS = Path(__file__).parent / "schema_dumps"

FAMILIES = {
    "features": specs.features,
    "objectives": specs.objectives,
    "constraints": specs.constraints,
    "domains": specs.domain,
    "inputs": specs.inputs,
    "outputs": specs.outputs,
    "constraints_containers": specs.constraints_container,
    "engineered_features": specs.engineered_features,
}


def mixed_domain() -> Domain:
    """A domain that nests every kind of submodel a domain can contain."""
    return Domain(
        inputs=[
            ContinuousInput(key="water", bounds=(0, 1)),
            ContinuousInput(key="ethanol", bounds=(0.1, 1), allow_zero=True),
            ContinuousInput(key="temperature", bounds=(20, 80), unit="°C"),
            DiscreteInput(key="stirrer", values=[100, 200, 400]),
            CategoricalInput(
                key="solvent",
                categories=["water", "ethanol", "propanol"],
                allowed=[True, True, False],
                descriptors=Descriptors(
                    columns={"logP": [-1.4, -0.3, 0.3]},
                    structure=["O", "CCO", "CCCO"],
                ),
            ),
        ],
        outputs=[
            ContinuousOutput(
                key="yield", objective=MaximizeSigmoidObjective(tp=50, steepness=0.5)
            ),
            ContinuousOutput(key="cost", objective=MinimizeObjective(bounds=(0, 10))),
            CategoricalOutput(
                key="phase",
                categories=["solid", "liquid"],
                objective=ConstrainedCategoricalObjective(
                    categories=["solid", "liquid"], desirability=[False, True]
                ),
            ),
        ],
        constraints=[
            LinearEqualityConstraint(
                features=["water", "ethanol"], coefficients=[1, 1], rhs=1
            ),
            LinearInequalityConstraint(
                features=["water", "temperature"], coefficients=[1, 0.01], rhs=1.5
            ),
            NChooseKConstraint(
                features=["water", "ethanol"],
                min_count=1,
                max_count=2,
                none_also_valid=False,
            ),
            NonlinearInequalityConstraint(
                features=["water", "ethanol"], expression="water**2 + ethanol**2 - 1"
            ),
            ProductInequalityConstraint(
                features=["water", "temperature"], exponents=[1, 1], rhs=60, sign=1
            ),
            InterpointEqualityConstraint(features=["temperature"], multiplicity=2),
            CategoricalExcludeConstraint(
                features=["solvent", "temperature"],
                conditions=[
                    SelectionCondition(selection=["water"]),
                    ThresholdCondition(threshold=60, operator=">"),
                ],
            ),
        ],
        context="Mixed formulation problem covering every kind of nested data model.",
    )


def freeze() -> Path:
    target = DUMPS / f"v{SCHEMA_VERSION}"
    if target.exists():
        raise FileExistsError(f"{target} exists; frozen dumps must not change.")
    target.mkdir(parents=True)
    for name, family in FAMILIES.items():
        dumps = []
        for spec in family.valids:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dumps.append(json.loads(spec.obj().model_dump_json()))
        if name == "domains":
            dumps.append(json.loads(mixed_domain().model_dump_json()))
        (target / f"{name}.json").write_text(
            json.dumps(dumps, indent=2, ensure_ascii=False) + "\n"
        )
    return target


if __name__ == "__main__":
    print(f"wrote {freeze()}")
