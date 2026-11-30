from bofire.data_models.strategies.api import (
    AlwaysTrueCondition,
    CombiCondition,
    DistinguishableParameters,
    DistinguishableValuesCondition,
    FeasibleExperimentCondition,
    NumberOfExperimentsCondition,
)
from tests.bofire.data_models.specs.specs import Specs


specs = Specs([])

specs.add_valid(
    AlwaysTrueCondition,
    dict,
)

specs.add_valid(
    NumberOfExperimentsCondition,
    lambda: {"n_experiments": 10},
)

specs.add_valid(
    CombiCondition,
    lambda: {
        "conditions": [
            NumberOfExperimentsCondition(n_experiments=5).model_dump(),
            AlwaysTrueCondition().model_dump(),
        ],
        "n_required_conditions": 2,
    },
)

specs.add_valid(
    FeasibleExperimentCondition,
    lambda: {"n_required_feasible_experiments": 3, "threshold": 0.95},
)

specs.add_valid(
    DistinguishableValuesCondition,
    lambda: {
        "features": {
            "x1": DistinguishableParameters(
                threshold=0.5, n_different_elements=3
            ).model_dump(),
            "y1": DistinguishableParameters(
                threshold=1.0, n_different_elements=2, n_max_elements=10
            ).model_dump(),
        },
    },
)

specs.add_invalid(
    DistinguishableValuesCondition,
    lambda: {
        "features": {
            "x1": {"threshold": 0.5, "n_different_elements": 3, "n_max_elements": 2}
        }
    },
    error=ValueError,
    message="`n_max_elements` must not be smaller than `n_different_elements`.",
)

specs.add_invalid(
    DistinguishableValuesCondition,
    lambda: {"features": {}},
    error=ValueError,
    message="Dictionary should have at least 1 item",
)
