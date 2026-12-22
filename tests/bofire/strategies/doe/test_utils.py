import importlib.util
import sys
import warnings
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest
import scipy.optimize as doe_utils_scipy_optimize
from scipy import sparse
from scipy.optimize import OptimizeResult

from bofire.data_models.constraints.api import (
    InterpointEqualityConstraint,
    LinearEqualityConstraint,
    LinearInequalityConstraint,
    NChooseKConstraint,
    NonlinearEqualityConstraint,
    NonlinearInequalityConstraint,
)
from bofire.data_models.domain.api import Domain, Inputs
from bofire.data_models.features.api import (
    CategoricalInput,
    ContinuousInput,
    ContinuousOutput,
    DiscreteInput,
)
from bofire.strategies.doe import utils as doe_utils
from bofire.strategies.doe.objective import DOptimalityCriterion, get_objective_function
from bofire.strategies.doe.utils import (
    ConstraintWrapper,
    _minimize,
    _solve,
    constraints_as_scipy_constraints,
    convert_formula_to_string,
    formula_str_to_fully_continuous,
    get_formula_from_string,
    n_zero_eigvals,
    sample_starting_designs,
)


CYIPOPT_AVAILABLE = importlib.util.find_spec("cyipopt") is not None
POUNCE_AVAILABLE = importlib.util.find_spec("pounce") is not None


@pytest.mark.parametrize("n_experiments", [5, 6, 8])
def test_doe_mixture_public_ask(n_experiments):
    """Issue #842: strategy.ask(n_experiments) must return the requested valid rows.

    Requests of 5, 6, and 8 are below, equal to, and above the six feasible
    pair patterns; eight experiments therefore require pattern reuse.
    """
    from bofire.data_models.strategies.api import DoEStrategy as DoEDataModel
    from bofire.data_models.strategies.doe import SpaceFillingCriterion
    from bofire.strategies.doe_strategy import DoEStrategy

    keys = [f"x{i}" for i in range(4)]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 0.6)) for k in keys],
        constraints=[
            NChooseKConstraint(
                features=keys, min_count=0, max_count=2, none_also_valid=False
            ),
            LinearEqualityConstraint(features=keys, coefficients=[1] * 4, rhs=1),
        ],
    )
    strategy = DoEStrategy(
        data_model=DoEDataModel(
            domain=domain, criterion=SpaceFillingCriterion(), seed=42
        )
    )
    before = domain.model_dump()
    candidates = strategy.ask(n_experiments)
    assert len(candidates) == n_experiments
    domain.validate_candidates(candidates, only_inputs=True, tol=1e-4)
    assert domain.model_dump() == before


def get_formula_from_string_recursion_limit():
    # save recursion limit
    recursion_limit = sys.getrecursionlimit()

    # get formula for very large model
    model = ""
    for i in range(350):
        model += f"x{i} + "
    model = model[:-3]
    model = get_formula_from_string(model_type=model)

    terms = [f"x{i}" for i in range(350)]
    terms.append("1")

    for i in range(351):
        assert np.array(model, dtype=str)[i] in terms
        assert terms[i] in model

    assert recursion_limit == sys.getrecursionlimit()


def test_get_formula_from_string():
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(3)],
        outputs=[ContinuousOutput(key="y")],
    )

    # linear model
    terms = ["1", "x0", "x1", "x2"]
    model_formula = get_formula_from_string(inputs=domain.inputs, model_type="linear")
    assert all(term in terms for term in model_formula)
    assert all(term in np.array(model_formula, dtype=str) for term in terms)

    # linear and interaction
    terms = ["1", "x0", "x1", "x2", "x0:x1", "x0:x2", "x1:x2"]
    model_formula = get_formula_from_string(
        inputs=domain.inputs,
        model_type="linear-and-interactions",
    )
    assert all(term in terms for term in model_formula)
    assert all(term in np.array(model_formula, dtype=str) for term in terms)

    # linear and quadratic
    terms = ["1", "x0", "x1", "x2", "x0 ** 2", "x1 ** 2", "x2 ** 2"]
    model_formula = get_formula_from_string(
        inputs=domain.inputs,
        model_type="linear-and-quadratic",
    )
    assert all(term in terms for term in model_formula)
    assert all(term in np.array(model_formula, dtype=str) for term in terms)

    # fully quadratic
    terms = [
        "1",
        "x0",
        "x1",
        "x2",
        "x0:x1",
        "x0:x2",
        "x1:x2",
        "x0 ** 2",
        "x1 ** 2",
        "x2 ** 2",
    ]
    model_formula = get_formula_from_string(
        inputs=domain.inputs, model_type="fully-quadratic"
    )
    assert all(term in terms for term in model_formula)
    assert all(term in np.array(model_formula, dtype=str) for term in terms)

    # custom model
    terms_lhs = ["y"]
    terms_rhs = ["1", "x0", "x0 ** 2", "x0:x1"]
    model_formula = get_formula_from_string(
        inputs=domain.inputs,
        model_type="y ~ 1 + x0 + x0:x1 + {x0**2}",
        rhs_only=False,
    )
    assert all(term in terms_lhs for term in model_formula.lhs)
    assert all(term in str(model_formula.lhs) for term in terms_lhs)
    assert all(term in terms_rhs for term in model_formula.rhs)
    assert all(term in np.array(model_formula.rhs, dtype=str) for term in terms_rhs)

    # get formula without model: valid input
    model = "x1 + x2 + x3"
    model = get_formula_from_string(model_type=model)
    assert str(model) == "1 + x1 + x2 + x3"

    # get formula without model: invalid input
    with pytest.raises(AssertionError):
        model = get_formula_from_string("linear")

    # get formula for very large model
    model = ""
    for i in range(350):
        model += f"x{i} + "
    model = model[:-3]
    model = get_formula_from_string(model_type=model)

    terms = [f"x{i}" for i in range(350)]
    terms.append("1")

    for i in range(351):
        assert list(model)[i] in terms
        assert terms[i] in np.array(model, dtype=str)


def test_n_zero_eigvals_unconstrained():
    # 5 continuous
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i + 1}", bounds=(0, 100)) for i in range(5)],
        outputs=[ContinuousOutput(key="y")],
    )

    assert n_zero_eigvals(domain=domain, model_type="linear") == 0
    assert n_zero_eigvals(domain=domain, model_type="linear-and-quadratic") == 0
    assert n_zero_eigvals(domain=domain, model_type="linear-and-interactions") == 0
    assert n_zero_eigvals(domain=domain, model_type="fully-quadratic") == 0


def test_n_zero_eigvals_constrained():
    # 3 continuous & 2 discrete inputs, 1 mixture constraint
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="x1", bounds=(0, 100)),
            ContinuousInput(key="x2", bounds=(0, 100)),
            ContinuousInput(key="x3", bounds=(0, 100)),
            DiscreteInput(key="discrete1", values=[0, 1, 5]),
            DiscreteInput(key="discrete2", values=[0, 1]),
        ],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            LinearEqualityConstraint(
                features=["x1", "x2", "x3"],
                coefficients=[1, 1, 1],
                rhs=1,
            ),
        ],
    )

    # Comment DL: in the test in the doe package discrete was sampled as continuous
    # thus there was one degree of freedom more if quadratic terms where added.
    # Here, discretes are sampled within their respective domain, thus discrete2==discrete2**2 always
    # thus we have one degree of freedom less.
    # discrete2**2 (with only two levels) is no longer in the formula so  counts for linear-and quadratic and quadratic are updated accordingly.
    assert n_zero_eigvals(domain, "linear") == 1
    assert n_zero_eigvals(domain, "linear-and-quadratic") == 1
    assert n_zero_eigvals(domain, "linear-and-interactions") == 3
    assert n_zero_eigvals(domain, "fully-quadratic") == 6

    # TODO: NChooseK?


def test_number_of_model_terms():
    # 5 continuous inputs
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(5)],
        outputs=[ContinuousOutput(key="y")],
    )

    formula = get_formula_from_string(inputs=domain.inputs, model_type="linear")
    assert len(formula) == 6

    formula = get_formula_from_string(
        inputs=domain.inputs, model_type="linear-and-quadratic"
    )
    assert len(formula) == 11

    formula = get_formula_from_string(
        inputs=domain.inputs,
        model_type="linear-and-interactions",
    )
    assert len(formula) == 16

    formula = get_formula_from_string(
        inputs=domain.inputs, model_type="fully-quadratic"
    )
    assert len(formula) == 21

    # 3 continuous & 2 discrete inputs
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="x1", bounds=(0, 100)),
            ContinuousInput(key="x2", bounds=(0, 100)),
            ContinuousInput(key="x3", bounds=(0, 100)),
            DiscreteInput(key="discrete1", values=[0, 1, 5]),
            DiscreteInput(key="discrete2", values=[0, 1]),
        ],
        outputs=[ContinuousOutput(key="y")],
    )

    formula = get_formula_from_string(inputs=domain.inputs, model_type="linear")
    assert len(formula) == 6

    formula = get_formula_from_string(
        inputs=domain.inputs, model_type="linear-and-quadratic"
    )
    assert len(formula) == 10  # discrete2 has only 2 levels, no quadratic term

    formula = get_formula_from_string(
        inputs=domain.inputs,
        model_type="linear-and-interactions",
    )
    assert len(formula) == 16

    formula = get_formula_from_string(
        inputs=domain.inputs, model_type="fully-quadratic"
    )
    assert len(formula) == 20  # discrete2 has only 2 levels, no quadratic term


def test_constraints_as_scipy_constraints():
    # test domains from the paper "The construction of D- and I-optimal designs for
    # mixture experiments with linear constraints on the components" by R. Coetzer and
    # L. M. Haines.
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key=f"x{1}", bounds=(0, 1)),
            ContinuousInput(key=f"x{2}", bounds=(0.1, 1)),
            ContinuousInput(key=f"x{3}", bounds=(0, 0.6)),
        ],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            LinearEqualityConstraint(
                features=["x1", "x2", "x3"],
                coefficients=[1, 1, 1],
                rhs=1,
            ),
            LinearInequalityConstraint(
                features=["x1", "x2"],
                coefficients=[5, 4],
                rhs=3.9,
            ),
            LinearInequalityConstraint(
                features=["x1", "x2"],
                coefficients=[-20, 5],
                rhs=-3,
            ),
        ],
    )

    n_experiments = 2

    # Now returns old-style dict constraints with a sparse (coo) jac.
    # scipy convention: "eq" → g(x)==0, "ineq" → g(x)>=0.
    constraints = constraints_as_scipy_constraints(domain, n_experiments)
    n = len(domain.inputs) * n_experiments
    assert [c["type"] for c in constraints] == ["eq", "ineq", "ineq"]
    for c in constraints:
        J = c["jac"](np.zeros(n))
        assert sparse.issparse(J)
        assert J.shape == (n_experiments, n)

    # mixture equality (normalized): jac == block-diagonal A, fun(0) == -rhs/norm
    A_eq = np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]) / np.sqrt(3)
    assert np.allclose(constraints[0]["jac"](np.zeros(n)).toarray(), A_eq)
    assert np.allclose(constraints[0]["fun"](np.zeros(n)), -np.ones(2) / np.sqrt(3))

    # first inequality (A x <= ub): jac == -A, fun(0) == ub == 3.9/||[5,4]||
    ub1 = 3.9 / np.linalg.norm([5, 4])
    r1 = np.array([5, 4, 0]) / np.linalg.norm([5, 4])
    A1 = np.zeros((2, 6))
    A1[0, :3], A1[1, 3:] = r1, r1
    assert np.allclose(constraints[1]["jac"](np.zeros(n)).toarray(), -A1)
    assert np.allclose(constraints[1]["fun"](np.zeros(n)), ub1 * np.ones(2))

    # domain with nonlinear constraints (g = x1**2 + x2**2 - 1)
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i + 1}", bounds=(0, 1)) for i in range(3)],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            NonlinearEqualityConstraint(
                expression="x1**2 + x2**2 - 1",
                features=["x1", "x2", "x3"],
            ),
            NonlinearInequalityConstraint(
                expression="x1**2 + x2**2 - 1",
                features=["x1", "x2", "x3"],
            ),
        ],
    )

    constraints = constraints_as_scipy_constraints(domain, n_experiments)
    # equality: fun = g(x); inequality (g<=0): fun = -g(x). At x=1, g=[1,1].
    assert constraints[0]["type"] == "eq"
    assert np.allclose(constraints[0]["fun"](np.ones(6)), [1, 1])
    assert sparse.issparse(constraints[0]["jac"](np.ones(6)))
    assert constraints[1]["type"] == "ineq"
    assert np.allclose(constraints[1]["fun"](np.ones(6)), [-1, -1])

    # TODO NChooseKConstraint requires input lower_bounds to be 0.
    # can we lift this requirement?

    inputs = [ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(4)]

    domain = Domain.from_lists(
        inputs=inputs,
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            NChooseKConstraint(
                features=[i.key for i in inputs],
                max_count=2,
                min_count=0,
                none_also_valid=True,
            ),
        ],
    )
    n_experiments = 1

    constraints = constraints_as_scipy_constraints(
        domain,
        n_experiments,
        ignore_nchoosek=True,
    )
    assert len(constraints) == 0

    constraints = constraints_as_scipy_constraints(
        domain,
        n_experiments,
        ignore_nchoosek=False,
    )
    # NChooseK is an upper-sided inequality (g<=0) → "ineq", fun = -g(x).
    assert len(constraints) == 1
    assert constraints[0]["type"] == "ineq"
    assert np.allclose(
        constraints[0]["fun"](np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])),
        [-2, 0, 0],
    )

    # domain with batch (interpoint) constraint
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(3)],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            InterpointEqualityConstraint(features=["x0"], multiplicity=3),
        ],
    )
    n_experiments = 5

    constraints = constraints_as_scipy_constraints(domain, n_experiments)
    assert len(constraints) == 1
    assert constraints[0]["type"] == "eq"
    A = np.array(
        [
            [1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0],
        ],
        dtype=float,
    )
    assert np.allclose(constraints[0]["jac"](np.zeros(15)).toarray(), A)
    assert np.allclose(constraints[0]["fun"](np.zeros(15)), np.zeros(3))


def test_ConstraintWrapper():
    # define domain with all types of constraints
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i + 1}", bounds=(0, 1)) for i in range(4)],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            LinearEqualityConstraint(
                features=["x1", "x2", "x3", "x4"],
                coefficients=[1, 1, 1, 1],
                rhs=1,
            ),
            LinearInequalityConstraint(
                features=["x1", "x2", "x3", "x4"],
                coefficients=[1, 1, 1, 1],
                rhs=1,
            ),
            NonlinearEqualityConstraint(
                expression="x1**2 + x2**2 + x3**2 + x4**2 - 1",
                features=["x1", "x2", "x3", "x4"],
                jacobian_expression="[2*x1, 2*x2, 2*x3, 2*x4]",
            ),
            NonlinearInequalityConstraint(
                expression="x1**2 + x2**2 + x3**2 + x4**2 - 1",
                features=["x1", "x2", "x3", "x4"],
                jacobian_expression="[2*x1, 2*x2, 2*x3, 2*x4]",
            ),
            NonlinearEqualityConstraint(
                expression="x1**2 + x4**2 - 1",
                features=["x1", "x4"],
                jacobian_expression="[2*x1, 2*x4]",
            ),
        ],
    )

    x = np.array([[1, 1, 1, 1], [0.5, 0.5, 0.5, 0.5], [3, 2, 1, 0]]).flatten()

    # linear equality
    c = ConstraintWrapper(domain.constraints[0], domain, n_experiments=3)
    assert np.allclose(c(x), np.array([1.5, 0.5, 2.5]))
    assert np.allclose(
        c.jacobian_coo(x).toarray(),
        0.5
        * np.array(
            [
                [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            ],
        ),
    )

    # linear inequality
    c = ConstraintWrapper(domain.constraints[1], domain, n_experiments=3)
    assert np.allclose(c(x), np.array([1.5, 0.5, 2.5]))
    assert np.allclose(
        c.jacobian_coo(x).toarray(),
        0.5
        * np.array(
            [
                [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            ],
        ),
    )

    # nonlinear equality
    c = ConstraintWrapper(domain.constraints[2], domain, n_experiments=3)
    assert np.allclose(c(x), np.array([3, 0, 13]))
    assert np.allclose(
        c.jacobian_coo(x).toarray(),
        np.array(
            [
                [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 6, 4, 2, 0],
            ],
        ),
    )

    # nonlinear inequality
    c = ConstraintWrapper(domain.constraints[3], domain, n_experiments=3)
    assert np.allclose(c(x), np.array([3, 0, 13]))
    assert np.allclose(
        c.jacobian_coo(x).toarray(),
        np.array(
            [
                [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 6, 4, 2, 0],
            ],
        ),
    )

    # constraint not containing all inputs from domain
    c = ConstraintWrapper(domain.constraints[4], domain, n_experiments=3)
    assert np.allclose(c(x), np.array([1, -0.5, 8]))
    assert np.allclose(
        c.jacobian_coo(x).toarray(),
        np.array(
            [
                [2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0],
            ],
        ),
    )


def _box_bounds(domain, n_experiments):
    """Bounds of every variable of a design for a domain without NChooseK."""
    return [tuple(f.bounds) for f in domain.inputs.get(ContinuousInput)] * n_experiments


def _mixture_doe_setup(n_experiments=4):
    criterion = DOptimalityCriterion(formula="linear")
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="x1", bounds=(0, 1)),
            ContinuousInput(key="x2", bounds=(0, 1)),
            ContinuousInput(key="x3", bounds=(0, 1)),
        ],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            LinearEqualityConstraint(
                features=["x1", "x2", "x3"], coefficients=[1, 1, 1], rhs=1
            ),
        ],
    )
    objective_function = get_objective_function(
        criterion, domain=domain, n_experiments=n_experiments
    )
    x0 = domain.inputs.sample(n=n_experiments, seed=1).to_numpy().flatten()
    constraints = constraints_as_scipy_constraints(
        domain, n_experiments, ignore_nchoosek=True
    )
    bounds = _box_bounds(domain, n_experiments)
    return objective_function, x0, bounds, constraints, n_experiments


@pytest.mark.parametrize("optimizer", ["ipopt", "pounce", "scipy"])
def test_minimize(optimizer):
    """Each backend reaches a feasible design of the same (D-optimal) quality."""
    if optimizer == "ipopt" and not CYIPOPT_AVAILABLE:
        pytest.skip("cyipopt required")
    if optimizer == "pounce" and not POUNCE_AVAILABLE:
        pytest.skip("pounce required")
    obj, x0, bounds, constraints, n = _mixture_doe_setup()

    ref = _minimize(
        obj,
        x0,
        bounds,
        constraints,
        optimizer="scipy",
        optimizer_options={"max_iter": 500},
    ).reshape(n, 3)
    res = _minimize(
        obj,
        x0,
        bounds,
        constraints,
        optimizer=optimizer,
        optimizer_options={"max_iter": 500, "print_level": 0},
    ).reshape(n, 3)

    # feasible (mixture sum = 1 per experiment) and same optimum value as scipy
    assert np.allclose(res.sum(axis=1), 1.0, atol=1e-6)
    assert abs(obj.evaluate(res.flatten()) - obj.evaluate(ref.flatten())) < 1e-3


@pytest.mark.parametrize("optimizer", ["ipopt", "pounce", "scipy"])
def test_minimize_box_only(optimizer):
    """A box-only DoE (no general constraints) goes to the chosen backend and
    stays within bounds."""
    if optimizer == "ipopt" and not CYIPOPT_AVAILABLE:
        pytest.skip("cyipopt required")
    if optimizer == "pounce" and not POUNCE_AVAILABLE:
        pytest.skip("pounce required")
    n_experiments = 4
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in (1, 2, 3)],
        outputs=[ContinuousOutput(key="y")],
    )
    obj = get_objective_function(
        DOptimalityCriterion(formula="linear"),
        domain=domain,
        n_experiments=n_experiments,
    )
    x0 = domain.inputs.sample(n=n_experiments, seed=1).to_numpy().flatten()
    constraints = constraints_as_scipy_constraints(
        domain, n_experiments, ignore_nchoosek=True
    )
    assert constraints == []
    bounds = _box_bounds(domain, n_experiments)

    res = _solve(
        obj,
        x0,
        bounds,
        constraints,
        optimizer=optimizer,
        optimizer_options={"max_iter": 500, "print_level": 0},
    )
    assert (res.x >= -1e-6).all() and (res.x <= 1 + 1e-6).all()
    assert obj.evaluate(res.x) < obj.evaluate(x0)


@pytest.mark.parametrize("optimizer", ["ipopt", "pounce", "scipy"])
def test_solve_linear_and_nonlinear_inequalities(optimizer):
    """Each backend returns a feasible design for a mixture with a
    linear and a nonlinear inequality (sparse dict Jacobians for pounce and
    cyipopt, densified ones for SLSQP)."""
    if optimizer == "ipopt" and not CYIPOPT_AVAILABLE:
        pytest.skip("cyipopt required")
    if optimizer == "pounce" and not POUNCE_AVAILABLE:
        pytest.skip("pounce required")
    n_experiments = 8
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in (1, 2, 3)],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            LinearEqualityConstraint(
                features=["x1", "x2", "x3"], coefficients=[1, 1, 1], rhs=1
            ),
            LinearInequalityConstraint(
                features=["x1", "x2"], coefficients=[1, 1], rhs=0.8
            ),
            NonlinearInequalityConstraint(
                expression="x1**2 + x3**2 - 0.5",
                features=["x1", "x3"],
                jacobian_expression="[2*x1, 2*x3]",
            ),
        ],
    )
    obj = get_objective_function(
        DOptimalityCriterion(formula="linear"),
        domain=domain,
        n_experiments=n_experiments,
    )
    x0 = domain.inputs.sample(n=n_experiments, seed=1).to_numpy().flatten()
    res = _solve(
        obj,
        x0,
        _box_bounds(domain, n_experiments),
        constraints_as_scipy_constraints(domain, n_experiments),
        optimizer=optimizer,
        optimizer_options={"max_iter": 500, "print_level": 0},
    )
    design = pd.DataFrame(res.x.reshape(n_experiments, 3), columns=["x1", "x2", "x3"])
    assert domain.constraints.is_fulfilled(design, tol=1e-5).all()
    # x0 violates the mixture constraint, so its objective is no reference;
    # a finite D-criterion means the design is not degenerate
    assert np.isfinite(obj.evaluate(res.x))


@pytest.mark.parametrize(
    "flag, optimizer, match",
    [
        ("POUNCE_AVAILABLE", "pounce", "pounce-solver"),
        ("CYIPOPT_AVAILABLE", "ipopt", "cyipopt"),
    ],
)
def test_solve_raises_if_backend_missing(monkeypatch, flag, optimizer, match):
    """A missing backend raises instead of silently switching to SLSQP."""

    monkeypatch.setattr(doe_utils, flag, False)
    obj, x0, bounds, constraints, _ = _mixture_doe_setup()
    with pytest.raises(ImportError, match=match):
        _solve(obj, x0, bounds, constraints, optimizer=optimizer)


def test_scipy_options_explicit_maxiter_wins_over_default_max_iter():
    from bofire.strategies.doe.utils import _scipy_options

    # find_local_max always sets max_iter=500; a user's scipy-style maxiter wins
    assert _scipy_options({"max_iter": 500, "maxiter": 50}) == {"maxiter": 50}
    assert _scipy_options({"max_iter": 500, "print_level": 0}) == {
        "maxiter": 500,
        "disp": False,
    }


def test_solve_raises_on_unknown_optimizer():
    obj, x0, bounds, constraints, _ = _mixture_doe_setup()
    with pytest.raises(ValueError, match="Unknown optimizer"):
        _solve(obj, x0, bounds, constraints, optimizer="slsqp")


@pytest.mark.skipif(not POUNCE_AVAILABLE, reason="requires pounce")
def test_solve_pounce_defaults_overridable(monkeypatch):
    """BoFire's pounce defaults are applied and user options win."""
    import pounce

    seen = {}
    real_minimize = pounce.minimize

    def fake_minimize(fun, x0, **kwargs):
        seen.update(kwargs)
        return real_minimize(fun, x0, **kwargs)

    monkeypatch.setattr(pounce, "minimize", fake_minimize)
    obj, x0, bounds, constraints, _ = _mixture_doe_setup()
    _solve(
        obj,
        x0,
        bounds,
        constraints,
        optimizer="pounce",
        optimizer_options={"acceptable_tol": 1e-4, "print_level": 0},
    )
    assert seen["mu_strategy"] == "adaptive"
    assert seen["acceptable_obj_change_tol"] == 1e-6
    assert seen["acceptable_constr_viol_tol"] == 1e-4
    assert seen["acceptable_tol"] == 1e-4


def test_constraint_jacobians_are_sparse_with_structural_pattern():
    """Every dict constraint returns a sparse Jacobian holding exactly the
    structurally nonzero entries, also where their value is 0 at x."""
    n_experiments, keys = 5, ["x1", "x2", "x3", "x4"]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in keys],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            LinearEqualityConstraint(features=keys, coefficients=[1] * 4, rhs=1),
            LinearInequalityConstraint(
                features=["x1", "x2"], coefficients=[1, 1], rhs=0.7
            ),
            NonlinearInequalityConstraint(
                expression="x1**2 + x2**2 - 0.5", features=["x1", "x2"]
            ),
        ],
    )
    constraints = constraints_as_scipy_constraints(domain, n_experiments)
    x = np.full(n_experiments * len(keys), 0.25)
    x[0 :: len(keys)] = 0.0  # d/dx1 (x1**2) == 0 for every experiment
    expected_nnz = [n_experiments * 4, n_experiments * 2, n_experiments * 2]
    assert [c["jac"](x).nnz for c in constraints] == expected_nnz
    assert all(sparse.issparse(c["jac"](x)) for c in constraints)


def _benchmark_mixture_domain(d):
    """Mixture of ``d`` ingredients with three linear inequalities, as in the
    pounce-vs-cyipopt benchmark of BoFire#772."""
    keys = [f"x{i}" for i in range(d)]
    return Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0.0, 1.0)) for k in keys],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            LinearEqualityConstraint(features=keys, coefficients=[1.0] * d, rhs=1.0),
            LinearInequalityConstraint(
                features=keys[:2], coefficients=[1.0, 1.0], rhs=0.5
            ),
            LinearInequalityConstraint(
                features=keys[2:4], coefficients=[-1.0, -1.0], rhs=-0.2
            ),
            LinearInequalityConstraint(
                features=keys[4:6], coefficients=[1.0, -2.0], rhs=0.0
            ),
        ],
    )


@pytest.mark.skipif(not POUNCE_AVAILABLE, reason="requires pounce")
def test_pounce_regression_d_optimal_mixture():
    """Guards against behaviour changes between pounce releases: the d=6
    benchmark problem must converge to a feasible design at least as good as
    the recorded optimum (pounce 0.16: 72.5999, cyipopt: 72.6000)."""
    from bofire.data_models.strategies.api import (
        RandomStrategy as RandomStrategyDataModel,
    )
    from bofire.strategies.doe.design import get_n_experiments
    from bofire.strategies.random import RandomStrategy

    domain = _benchmark_mixture_domain(6)
    formula = get_formula_from_string("linear-and-interactions", inputs=domain.inputs)
    n_experiments = get_n_experiments(formula)
    obj = get_objective_function(
        DOptimalityCriterion(formula="linear-and-interactions"),
        domain=domain,
        n_experiments=n_experiments,
    )
    x0 = (
        RandomStrategy(data_model=RandomStrategyDataModel(domain=domain, seed=0))
        .ask(n_experiments, raise_validation_error=False)
        .to_numpy()
        .flatten()
    )
    res = _solve(
        obj,
        x0,
        _box_bounds(domain, n_experiments),
        constraints_as_scipy_constraints(domain, n_experiments),
        optimizer="pounce",
        optimizer_options={"max_iter": 500, "print_level": 0},
    )
    assert res.info["status"] in (0, 1)  # solved / solved to acceptable level
    X = res.x.reshape(n_experiments, 6)
    assert np.allclose(X.sum(axis=1), 1.0, atol=1e-6)
    assert (X[:, 0] + X[:, 1] <= 0.5 + 1e-6).all()
    assert obj.evaluate(res.x) <= 72.60 * 1.005


@pytest.mark.parametrize(
    "removed",
    [
        {"use_cyipopt": True},
        {"ipopt_options": {}},
        {"use_hessian": True},
        {"verbose": True},
        {"sampling": [[0.1, 0.2, 0.7]]},
    ],
)
def test_doestrategy_rejects_removed_fields(removed):
    """Removed fields fail as unknown fields instead of being ignored."""
    from pydantic import ValidationError

    from bofire.data_models.strategies.api import DoEStrategy as _DoEStrategyDM

    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in (1, 2, 3)],
        outputs=[ContinuousOutput(key="y")],
    )
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _DoEStrategyDM(domain=domain, **removed)


def test_ioptimality_criterion_rejects_ipopt_options():
    from pydantic import ValidationError

    from bofire.data_models.strategies.doe import IOptimalityCriterion

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        IOptimalityCriterion(formula="linear", ipopt_options={})


def test_space_filling_criterion_rejects_sampling_fraction():
    from pydantic import ValidationError

    from bofire.data_models.strategies.doe import SpaceFillingCriterion

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SpaceFillingCriterion(sampling_fraction=0.3)


def test_convert_formula_to_string():
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(3)],
        outputs=[ContinuousOutput(key="y")],
    )

    formula = get_formula_from_string(
        inputs=domain.inputs, model_type="fully-quadratic"
    )

    formula_str = convert_formula_to_string(domain=domain, formula=formula)
    assert (
        formula_str
        == "torch.vstack([torch.ones_like(x0), x0, x1, x2, x0 ** 2, x1 ** 2, x2 ** 2,"
        + " x0*x1, x0*x2, x1*x2, ]).T"
    )


def test_formula_discrete_handled_like_continuous():
    domain_w_discrete = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=[0, 1]) for i in range(3)]
        + [DiscreteInput(key=f"x{i}", values=[0, 1, 2]) for i in range(3, 5)],
        outputs=[ContinuousOutput(key="y")],
    )
    domain_wo_discrete = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=[0, 1]) for i in range(3)]
        + [ContinuousInput(key=f"x{i}", bounds=[0, 1]) for i in range(3, 5)],
        outputs=[ContinuousOutput(key="y")],
    )

    for model_type in [
        "linear",
        "linear-and-interactions",
        "linear-and-quadratic",
        "fully-quadratic",
    ]:
        formula_w_discrete = get_formula_from_string(
            inputs=domain_w_discrete.inputs, model_type=model_type
        )
        formula_wo_discrete = get_formula_from_string(
            inputs=domain_wo_discrete.inputs, model_type=model_type
        )
        assert formula_w_discrete == formula_wo_discrete


def test_formula_discrete_too_few_levels():
    domain_w_discrete = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=[0, 1]) for i in range(3)]
        + [DiscreteInput(key=f"x{i}", values=[0, 1]) for i in range(3, 5)],
        outputs=[ContinuousOutput(key="y")],
    )
    domain_wo_discrete = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=[0, 1]) for i in range(3)]
        + [ContinuousInput(key=f"x{i}", bounds=[0, 1]) for i in range(3, 5)],
        outputs=[ContinuousOutput(key="y")],
    )

    for model_type in [
        "linear",
        "linear-and-interactions",
    ]:
        formula_w_discrete = get_formula_from_string(
            inputs=domain_w_discrete.inputs, model_type=model_type
        )
        formula_wo_discrete = get_formula_from_string(
            inputs=domain_wo_discrete.inputs, model_type=model_type
        )
        assert formula_w_discrete == formula_wo_discrete

    for model_type in [
        "linear-and-quadratic",
        "fully-quadratic",
    ]:
        formula_w_discrete = str(
            get_formula_from_string(
                inputs=domain_w_discrete.inputs, model_type=model_type
            )
        )

        formula_wo_discrete = str(
            get_formula_from_string(
                inputs=domain_wo_discrete.inputs, model_type=model_type
            )
        ).replace(" + x3 ** 2 + x4 ** 2", "")
        assert formula_w_discrete == formula_wo_discrete


def test_formula_str_to_fully_continuous():
    # Create a small example problem with categorical, continuous, and discrete variables
    inputs = Inputs(
        features=[
            CategoricalInput(
                key="color",
                categories=["red", "blue", "green"],
            ),
            ContinuousInput(
                key="color_intensity",
                bounds=(0.0, 1.0),
            ),
            CategoricalInput(
                key="material",
                categories=["plastic", "metal"],
            ),
            ContinuousInput(
                key="temperature",
                bounds=(20.0, 100.0),
            ),
            DiscreteInput(
                key="pressure",
                values=[1.0, 2.0, 3.0, 5.0, 10.0],
            ),
        ]
    )

    # Define a custom formula with interactions among categorical variables
    # This includes interaction between color and material
    custom_formula = (
        "color + material + temperature + pressure + color:material + color_intensity"
    )

    # Convert to fully continuous representation
    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )

    # Assert the expected formula explicitly
    expected_formula = "1 + aux_color_red + aux_color_blue + aux_material_plastic + temperature + pressure + color_intensity + aux_color_red:aux_material_plastic + aux_color_blue:aux_material_plastic"
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )

    custom_formula = "color + temperature + pressure + color_intensity"
    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )
    expected_formula = (
        "1 + aux_color_red + aux_color_blue + temperature + pressure + color_intensity"
    )
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )

    custom_formula = "material + temperature + pressure"
    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )
    expected_formula = "1 + aux_material_plastic + temperature + pressure"
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )

    custom_formula = "temperature:material + color_intensity + pressure:color"

    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )
    expected_formula = "1 + color_intensity + temperature:aux_material_plastic + pressure:aux_color_red + pressure:aux_color_blue"
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )

    custom_formula = "1 + color + material + temperature + pressure + color:material + temperature:material + pressure:color + color_intensity"
    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )
    expected_formula = "1 + aux_color_red + aux_color_blue + aux_material_plastic + temperature + pressure + color_intensity + aux_color_red:aux_material_plastic + aux_color_blue:aux_material_plastic + temperature:aux_material_plastic + pressure:aux_color_red + pressure:aux_color_blue"
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )


def test_formula_str_does_not_match_discrete_levels_emmits_warning():
    # Create a small example problem with categorical, continuous, and discrete variables

    inputs = Inputs(
        features=[
            CategoricalInput(
                key="color",
                categories=["red", "blue", "green"],
            ),
            ContinuousInput(
                key="color_intensity",
                bounds=(0.0, 1.0),
            ),
            CategoricalInput(
                key="material",
                categories=["plastic", "metal"],
            ),
            ContinuousInput(
                key="temperature",
                bounds=(20.0, 100.0),
            ),
            DiscreteInput(
                key="pressure",
                values=[0, 1],
            ),
        ]
    )

    # Define a custom formula with interactions among categorical variables
    # This includes interaction between color and material
    custom_formula = "color + material + temperature + { pressure ** 2 } + color:material + color_intensity"
    with pytest.warns(
        UserWarning,
        match="Discrete input pressure with 2 levels cannot represent a term of order 2 or higher.",
    ):
        formula_str_to_fully_continuous(
            formula_str=custom_formula,
            inputs=inputs,
        )


def test_formula_str_to_fully_continuous_does_not_match_nested_power():
    inputs = Inputs(
        features=[
            CategoricalInput(key="color", categories=["red", "blue"]),
            DiscreteInput(key="pressure", values=[0, 1]),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        formula_str_to_fully_continuous(
            formula_str="color + {pressure ** 2 + foo}",
            inputs=inputs,
        )

    assert not any(
        "Discrete input pressure" in str(warning.message) for warning in caught
    )


def test_formula_str_to_fully_continuous_rejects_structured_formula():
    inputs = Inputs(
        features=[
            CategoricalInput(key="color", categories=["red", "blue"]),
        ]
    )
    with pytest.raises(ValueError, match="formula_str_to_fully_continuous"):
        formula_str_to_fully_continuous(
            formula_str="y ~ color",
            inputs=inputs,
        )


def test_formula_str_to_fully_continuous_only_categoricals():
    # Create a small example problem with only categorical variables
    inputs = Inputs(
        features=[
            CategoricalInput(
                key="color",
                categories=["red", "blue", "green"],
            ),
            CategoricalInput(
                key="material",
                categories=["plastic", "metal"],
            ),
            CategoricalInput(
                key="material_shape",
                categories=["circle", "square"],
            ),
        ]
    )

    # Define a custom formula with interactions among categorical variables
    custom_formula = "color + material + color:material + material:material_shape"
    # Convert to fully continuous representation
    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )
    # Assert the expected formula explicitly
    expected_formula = (
        "1 + aux_color_red + aux_color_blue + aux_material_plastic"
        + " + aux_color_red:aux_material_plastic + aux_color_blue:aux_material_plastic"
        + " + aux_material_plastic:aux_material_shape_circle"
    )
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )

    custom_formula = "material:color + material_shape"
    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )
    expected_formula = "1 + aux_material_shape_circle + aux_material_plastic:aux_color_red + aux_material_plastic:aux_color_blue"
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )


def only_continuous_inputs_formula_str_to_fully_continuous():
    # Create a small example problem with only continuous and discrete variables
    inputs = Inputs(
        features=[
            ContinuousInput(
                key="length",
                bounds=(0.0, 10.0),
            ),
            DiscreteInput(
                key="width",
                values=[1.0, 2.0, 3.0],
            ),
            ContinuousInput(
                key="height",
                bounds=(5.0, 15.0),
            ),
        ]
    )

    # Define a custom formula
    custom_formula = "length + width + height + length:height"

    # Convert to fully continuous representation
    continuous_formula = formula_str_to_fully_continuous(
        formula_str=custom_formula,
        inputs=inputs,
    )

    # Assert the expected formula explicitly
    expected_formula = "1 + length + width + height + length:height"
    assert str(continuous_formula) == expected_formula, (
        f"Expected: {expected_formula}\nGot: {continuous_formula}"
    )


def _inactive_sets(domain, n_experiments=200, seed=0):
    """Sets of inactive inputs in one starting design.

    Also checks that every row's bounds either pin an input to zero or keep its
    own bounds, and that the starting point lies within them.
    """
    [(x0, bounds)] = sample_starting_designs(domain, n_experiments, seed=seed)
    keys = domain.inputs.get_keys()
    own = np.array([domain.inputs.get_by_key(k).bounds for k in keys], dtype=float)
    rows = np.array(bounds).reshape(n_experiments, len(keys), 2)
    x = x0.reshape(n_experiments, len(keys))
    pinned = (rows == 0).all(axis=2)
    assert (pinned | (rows == own).all(axis=2)).all()
    assert ((rows[:, :, 0] - 1e-9 <= x) & (x <= rows[:, :, 1] + 1e-9)).all()
    return {
        frozenset(k for k, is_pinned in zip(keys, row) if is_pinned) for row in pinned
    }


@pytest.mark.parametrize("max_count", [2, 3])
@pytest.mark.parametrize(
    "upper_bound, minimum_required",
    [(0.3, 4), (0.4, 3), (0.49, 3), (0.5, 2), (0.6, 2), (0.99, 2), (1.0, 1)],
)
def test_starting_designs_mixture_caps(max_count, upper_bound, minimum_required):
    """Issue #842: component caps of a mixture rule out sets with too few active
    components; caps 0.3 and 0.4 leave none or fewer, 0.49/0.5 straddle pairs and
    0.99/1.0 straddle singletons. The domain is not modified."""
    keys = [f"x{i}" for i in range(4)]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, upper_bound)) for k in keys],
        constraints=[
            NChooseKConstraint(
                features=keys, min_count=0, max_count=max_count, none_also_valid=False
            ),
            LinearEqualityConstraint(features=keys, coefficients=[1] * 4, rhs=1),
        ],
    )
    before = domain.model_dump()
    expected_count = sum(comb(4, k) for k in range(minimum_required, max_count + 1))
    if expected_count == 0:
        with pytest.raises(ValueError, match="Failed to sample a valid NChooseK"):
            sample_starting_designs(domain, 20, seed=0)
    else:
        inactive = _inactive_sets(domain)
        assert len(inactive) == expected_count
        assert all(minimum_required <= 4 - len(s) <= max_count for s in inactive)
    assert domain.model_dump() == before


@pytest.mark.parametrize(
    "scenario", ["inequality", "joint", "all_features_unpinned", "none"]
)
def test_starting_designs_linear_filter(scenario):
    """Issue #842: sets are checked against all linear constraints jointly."""
    keys = ["a", "b", "c"]
    constraints = [
        NChooseKConstraint(
            features=keys,
            min_count=3 if scenario == "all_features_unpinned" else 1,
            max_count=3 if scenario == "all_features_unpinned" else 2,
            none_also_valid=False,
        )
    ]
    if scenario == "inequality":
        constraints.append(
            LinearInequalityConstraint(
                features=["a", "b"], coefficients=[-1, -1], rhs=-0.5
            )
        )
    elif scenario == "joint":
        constraints.extend(
            [
                LinearEqualityConstraint(
                    features=["a", "b"], coefficients=[1, 1], rhs=1
                ),
                LinearInequalityConstraint(
                    features=["a", "b"], coefficients=[1, 1], rhs=0.5
                ),
            ]
        )
    elif scenario == "all_features_unpinned":
        constraints.append(
            LinearEqualityConstraint(features=keys, coefficients=[1] * 3, rhs=1)
        )
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in keys],
        constraints=constraints,
    )
    if scenario == "joint":
        with pytest.raises(ValueError, match="Failed to sample a valid NChooseK"):
            sample_starting_designs(domain, 5, seed=0)
        return
    expected = {frozenset()}
    if scenario != "all_features_unpinned":
        expected = {frozenset(s) for s in ["a", "b", "c", "ab", "ac", "bc"]}
        if scenario == "inequality":
            expected.remove(frozenset("ab"))
    assert _inactive_sets(domain) == expected


@pytest.mark.parametrize(
    "rhs, expected_inactive",
    [
        pytest.param(1.0, {frozenset("z")}, id="one-set"),
        pytest.param(
            0.75, {frozenset("z"), frozenset("b"), frozenset("bz")}, id="several-sets"
        ),
    ],
)
def test_starting_designs_feature_order(rhs, expected_inactive):
    """Issue #842: with inputs, constraint features and coefficients in different
    orders, the right named inputs are pinned."""
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="z", bounds=(0, 0.1)),
            ContinuousInput(key="b", bounds=(0, 0.3)),
            ContinuousInput(key="a", bounds=(0, 0.8)),
        ],
        constraints=[
            NChooseKConstraint(
                features=["z", "a", "b"],
                min_count=1,
                max_count=2,
                none_also_valid=False,
            ),
            LinearEqualityConstraint(
                features=["b", "z", "a"], coefficients=[2, 1, 1], rhs=rhs
            ),
        ],
    )
    assert _inactive_sets(domain) == expected_inactive


@pytest.mark.parametrize("scenario", ["equality", "inequality"])
def test_starting_designs_signed_coefficients(scenario):
    """Issue #842: for a-2*b = -1 (or <= -1), b=0 needs a=-1, outside its bounds,
    so only pinning a remains."""
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(0, 0.4)),
            ContinuousInput(key="b", bounds=(0, 0.6)),
        ],
        constraints=[
            NChooseKConstraint(
                features=["a", "b"], min_count=1, max_count=1, none_also_valid=False
            ),
            (
                LinearEqualityConstraint
                if scenario == "equality"
                else LinearInequalityConstraint
            )(features=["b", "a"], coefficients=[-2, 1], rhs=-1),
        ],
    )
    assert _inactive_sets(domain) == {frozenset("a")}


def test_starting_designs_surface_solver_failure(monkeypatch):
    """Issue #842: a numerical LP failure is raised, not read as infeasibility."""
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b"]],
        constraints=[
            NChooseKConstraint(
                features=["a", "b"], min_count=1, max_count=1, none_also_valid=False
            ),
            LinearEqualityConstraint(features=["a", "b"], coefficients=[1, 1], rhs=1),
            LinearInequalityConstraint(
                features=["a", "b"], coefficients=[-1, -1], rhs=0
            ),
        ],
    )

    def failed_lp(*args, **kwargs):
        return OptimizeResult(success=False, status=4, message="numerical failure")

    monkeypatch.setattr(doe_utils_scipy_optimize, "linprog", failed_lp)
    with pytest.raises(RuntimeError, match="numerical failure"):
        sample_starting_designs(domain, 5, seed=0)


def test_starting_designs_without_nchoosek():
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i + 1}", bounds=(0, 1)) for i in range(5)],
        outputs=[ContinuousOutput(key="y")],
    )
    [(x0, bounds)] = sample_starting_designs(domain, n_experiments=4, seed=0)
    assert bounds == [(0.0, 1.0)] * 20
    assert x0.shape == (20,)
    assert ((0 <= x0) & (x0 <= 1)).all()


@pytest.mark.parametrize(
    "non_continuous",
    [
        DiscreteInput(key="d", values=[0, 1]),
        CategoricalInput(key="c", categories=["u", "v"]),
    ],
)
def test_starting_designs_reject_mixed_domain(non_continuous):
    """Issue #842: bounds cover continuous inputs only, so a mixed domain must be
    relaxed first."""
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b", "x"]]
        + [non_continuous],
        constraints=[
            NChooseKConstraint(
                features=["a", "b", "x"],
                min_count=0,
                max_count=1,
                none_also_valid=True,
            )
        ],
    )
    with pytest.raises(ValueError, match="fully continuous domain"):
        sample_starting_designs(domain, 4, seed=0)


@pytest.mark.parametrize(
    "min_count, max_count, none_also_valid, expected_n_active",
    [
        (1, 2, False, {1, 2}),
        (0, 2, False, {0, 1, 2}),
        (2, 2, False, {2}),
        (2, 2, True, {0, 2}),
    ],
)
def test_starting_designs_nchoosek_counts(
    min_count, max_count, none_also_valid, expected_n_active
):
    """Every allowed number of active inputs occurs, including none when
    `min_count=0` or `none_also_valid`; inputs with `allow_zero` keep their
    positive lower bound when active."""
    keys = ["x0", "x1", "x2"]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(1, 2), allow_zero=True) for k in keys],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            NChooseKConstraint(
                features=keys,
                min_count=min_count,
                max_count=max_count,
                none_also_valid=none_also_valid,
            )
        ],
    )
    inactive = _inactive_sets(domain)
    assert inactive == {
        frozenset(c) for n in expected_n_active for c in combinations(keys, 3 - n)
    }


def test_starting_designs_overlapping_nchoosek():
    """Exactly one of {x0, x1} and exactly one of {x1, x2}."""
    keys = ["x0", "x1", "x2"]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in keys],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            NChooseKConstraint(
                features=["x0", "x1"], min_count=1, max_count=1, none_also_valid=False
            ),
            NChooseKConstraint(
                features=["x1", "x2"], min_count=1, max_count=1, none_also_valid=False
            ),
        ],
    )
    assert _inactive_sets(domain) == {frozenset({"x0", "x2"}), frozenset({"x1"})}


def test_starting_designs_allow_zero_without_nchoosek():
    """An `allow_zero` input outside any NChooseK constraint is zero in some
    experiments and within its bounds in the others."""
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(0.2, 1), allow_zero=True),
            ContinuousInput(key="b", bounds=(0, 1)),
        ],
        outputs=[ContinuousOutput(key="y")],
    )
    assert _inactive_sets(domain) == {frozenset(), frozenset("a")}


def test_starting_designs_follow_seed():
    keys = [f"x{i}" for i in range(4)]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in keys],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            NChooseKConstraint(
                features=keys, min_count=0, max_count=1, none_also_valid=True
            ),
            LinearInequalityConstraint(features=keys, coefficients=[1] * 4, rhs=1),
        ],
    )

    def draw(seed, n_designs=1):
        return sample_starting_designs(domain, 12, n_designs=n_designs, seed=seed)

    (x0, bounds), *_ = draw(0)
    (x0_again, bounds_again), *_ = draw(0)
    np.testing.assert_array_equal(x0, x0_again)
    assert bounds == bounds_again
    assert draw(1)[0][1] != bounds
    # the first design does not depend on how many are drawn
    (x0_first, bounds_first), second = draw(0, n_designs=2)
    np.testing.assert_array_equal(x0_first, x0)
    assert bounds_first == bounds
    assert second[1] != bounds


def test_starting_designs_fall_back_on_any_sampler_error(monkeypatch):
    """Any error of the random sampler, not only a ValueError, falls back to
    uniform points within each experiment's bounds."""

    def fail(*args, **kwargs):
        raise RuntimeError("sampler broke")

    monkeypatch.setattr(doe_utils.RandomStrategy, "ask", fail)
    keys = ["a", "b", "c"]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in keys],
        outputs=[ContinuousOutput(key="y")],
        constraints=[
            NChooseKConstraint(
                features=keys, min_count=1, max_count=1, none_also_valid=False
            )
        ],
    )
    with pytest.warns(UserWarning, match="sampler broke"):
        [(x0, bounds)] = sample_starting_designs(domain, 6, seed=0)
    lower, upper = np.array(bounds).T
    assert ((lower <= x0) & (x0 <= upper)).all()
