import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from bofire.data_models.constraints.api import (
    LinearEqualityConstraint,
    LinearInequalityConstraint,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import (
    CategoricalInput,
    ContinuousInput,
    DiscreteInput,
)
from bofire.utils import linear_feasibility
from bofire.utils.linear_feasibility import (
    is_linearly_feasible,
    is_linearly_feasible_system,
)


def _mixture_domain(rhs: float = 1.0) -> Domain:
    return Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b", "c"]],
        constraints=[
            LinearEqualityConstraint(
                features=["a", "b", "c"], coefficients=[1, 1, 1], rhs=rhs
            )
        ],
    )


@pytest.mark.parametrize(
    "zeroed_keys, expected",
    [
        ([], True),
        (["a"], True),
        (["a", "b"], True),
        (["a", "b", "c"], False),
    ],
)
def test_is_linearly_feasible_mixture(zeroed_keys, expected):
    assert is_linearly_feasible(_mixture_domain(), zeroed_keys) is expected


def test_is_linearly_feasible_pinned_sum_too_small():
    # two features in [0, 0.3] can reach at most 0.6 < 1
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(0, 0.3)),
            ContinuousInput(key="b", bounds=(0, 0.3)),
            ContinuousInput(key="c", bounds=(0, 1)),
        ],
        constraints=[
            LinearEqualityConstraint(
                features=["a", "b", "c"], coefficients=[1, 1, 1], rhs=1.0
            )
        ],
    )
    assert is_linearly_feasible(domain, ["c"]) is False
    assert is_linearly_feasible(domain, ["a"]) is True


def test_is_linearly_feasible_rows_contradict_each_other():
    # each row is attainable alone, but not together
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b"]],
        constraints=[
            LinearEqualityConstraint(features=["a", "b"], coefficients=[1, 1], rhs=1.5),
            LinearInequalityConstraint(
                features=["a", "b"], coefficients=[1, 1], rhs=1.0
            ),
        ],
    )
    assert is_linearly_feasible(domain) is False


def test_is_linearly_feasible_without_constraints():
    domain = Domain.from_lists(inputs=[ContinuousInput(key="a", bounds=(0, 1))])
    assert is_linearly_feasible(domain, ["a"]) is True


def test_is_linearly_feasible_mixed_domain():
    domain = Domain.from_lists(
        inputs=[
            CategoricalInput(key="cat", categories=["x", "y"]),
            ContinuousInput(key="a", bounds=(0, 1)),
            DiscreteInput(key="d", values=[1, 2]),
            ContinuousInput(key="b", bounds=(0, 1)),
        ],
        constraints=[
            LinearEqualityConstraint(features=["a", "b"], coefficients=[1, 1], rhs=1.0)
        ],
    )
    assert is_linearly_feasible(domain, ["a"]) is True
    assert is_linearly_feasible(domain, ["a", "b"]) is False


def test_is_linearly_feasible_does_not_modify_domain():
    domain = _mixture_domain()
    is_linearly_feasible(domain, ["a", "b"])
    assert domain.inputs.get_by_key("a").bounds == (0, 1)


def test_is_linearly_feasible_allow_zero_inactive_is_pinned_to_zero():
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(0, 1)),
            ContinuousInput(key="b", bounds=(0, 1)),
            ContinuousInput(key="s", bounds=(1, 2), allow_zero=True),
        ],
        constraints=[
            LinearEqualityConstraint(features=["a", "s"], coefficients=[1, 1], rhs=0.5)
        ],
    )
    assert is_linearly_feasible(domain, ["s"]) is True
    assert is_linearly_feasible(domain, ["b"]) is False


@pytest.mark.parametrize("scale", [1.0, 1e-9])
@pytest.mark.parametrize("constraint_type", ["equality", "inequality"])
def test_is_linearly_feasible_independent_of_constraint_scale(scale, constraint_type):
    """Rescaling a constraint must not let the absolute tolerance hide a conflict.

    With b pinned to zero, a alone must reach 1 but is capped at 0.6.
    """
    constraint = (
        LinearEqualityConstraint(
            features=["a", "b"], coefficients=[scale, scale], rhs=scale
        )
        if constraint_type == "equality"
        else LinearInequalityConstraint(
            features=["a", "b"], coefficients=[-scale, -scale], rhs=-scale
        )
    )
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 0.6)) for k in ["a", "b"]],
        constraints=[constraint],
    )
    assert is_linearly_feasible(domain, ["b"]) is False
    assert is_linearly_feasible(domain) is True


def test_is_linearly_feasible_system_without_rows():
    empty = np.zeros((0, 2))
    assert is_linearly_feasible_system(
        empty, np.zeros(0), empty, np.zeros(0), np.array([[0.0, 1.0], [0.0, 1.0]])
    )


@pytest.mark.parametrize(
    "constraint_type", [LinearEqualityConstraint, LinearInequalityConstraint]
)
def test_is_linearly_feasible_signed_coefficients(constraint_type):
    """For a - 2 b = -1 (or <= -1), b = 0 needs a = -1, outside its bounds."""
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(0, 0.4)),
            ContinuousInput(key="b", bounds=(0, 0.6)),
        ],
        constraints=[
            constraint_type(features=["b", "a"], coefficients=[-2, 1], rhs=-1)
        ],
    )
    assert is_linearly_feasible(domain, ["a"])
    assert not is_linearly_feasible(domain, ["b"])


def test_is_linearly_feasible_raises_on_solver_failure(monkeypatch):
    """A numerical failure of the linear program is not read as infeasibility."""
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b"]],
        constraints=[
            LinearEqualityConstraint(features=["a", "b"], coefficients=[1, 1], rhs=1),
            LinearInequalityConstraint(
                features=["a", "b"], coefficients=[-1, -1], rhs=0
            ),
        ],
    )

    def failed_lp(*args, **kwargs):
        return OptimizeResult(success=False, status=4, message="numerical failure")

    monkeypatch.setattr(linear_feasibility.opt, "linprog", failed_lp)
    with pytest.raises(RuntimeError, match="numerical failure"):
        is_linearly_feasible(domain)
