import importlib.util
import re
import sys
import warnings
from copy import copy
from itertools import combinations
from typing import List, Optional, Tuple, Union, cast, get_args

import numpy as np
import pandas as pd
import scipy.optimize as opt
from formulaic import Formula, SimpleFormula
from scipy import sparse

from bofire.data_models.constraints.api import (
    Constraint,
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
    DiscreteInput,
    NumericalInput,
)
from bofire.data_models.features.continuous import ContinuousInput
from bofire.data_models.strategies.api import RandomStrategy as RandomStrategyDataModel
from bofire.data_models.strategies.doe import DEFAULT_DOE_OPTIMIZER, DoEOptimizer
from bofire.strategies.doe.objective_base import Objective
from bofire.strategies.doe.utils_categorical_discrete import (
    map_categorical_to_continuous,
)
from bofire.strategies.progress import AskProgressCallback, scipy_progress_callback
from bofire.strategies.random import RandomStrategy
from bofire.utils.nchoosek_sampler import ActiveSetSampler


CYIPOPT_AVAILABLE = importlib.util.find_spec("cyipopt") is not None
POUNCE_AVAILABLE = importlib.util.find_spec("pounce") is not None


def represent_categories_as_by_their_states(
    inputs: Inputs,
) -> Tuple[List[NumericalInput], List[ContinuousInput]]:
    all_but_one_categoricals = []
    if len(inputs.get([CategoricalInput])) > 0:
        inputs = copy(inputs)
        categorical_inputs = cast(
            list[CategoricalInput], inputs.get([CategoricalInput])
        )
        _, categorical_one_hot_variabes, _ = map_categorical_to_continuous(
            categorical_inputs=categorical_inputs
        )

        # enforce categoricals excluding each other
        all_but_one_categoricals = categorical_one_hot_variabes[:-1]
    numerical_inputs = cast(
        list[NumericalInput], list(inputs.get(excludes=[CategoricalInput]))
    )
    return numerical_inputs, all_but_one_categoricals


def formula_str_to_fully_continuous(
    formula_str: str,
    inputs: Inputs,
) -> str:
    """Converts a formula with categorical variables to a formula with only continuous variables by identifying the categorical variables and replacing them with their one-hot encoded counterparts.
    E.g., if a categorical variable "color" has states "red", "blue", "green", the formula term "color" is replaced with "{color_red + color_blue}".
    """
    for cat_input in inputs.get([CategoricalInput]):
        _, categorical_one_hot_variabes, _ = map_categorical_to_continuous(
            categorical_inputs=[cat_input]
        )
        one_hot_terms = " + ".join(
            [var.key for var in categorical_one_hot_variabes[:-1]]
        )
        # Use word boundaries to match only complete variable names
        pattern = r"\b" + re.escape(cat_input.key) + r"\b"
        formula_str = re.sub(pattern, "(" + f"{one_hot_terms}" + ")", formula_str)

    formula = Formula(  # ty: ignore[abstract-class-instantiation]
        formula_str
    )  # formula casting for expansion of terms like (a+b)*(c+d)
    if not isinstance(formula, SimpleFormula):
        raise ValueError(
            "formula_str_to_fully_continuous requires an unstructured formula."
        )
    terms = {str(term) for term in formula}
    for _input in inputs.get([DiscreteInput]):
        for k in range(
            2, len(_input.values) + 1
        ):  # arbitrary upper bound on number of levels of discrete input
            if (len(_input.values) <= k) and (_input.key + f" ** {k}" in terms):
                warnings.warn(
                    f"Discrete input {_input.key} with {len(_input.values)} levels cannot represent a term of order {k} or higher.",
                    UserWarning,
                )
                break
    return str(formula)


def get_formula_from_string(
    model_type: str | Formula = "linear",
    inputs: Optional[Inputs] = None,
    rhs_only: bool = True,
) -> Formula:
    """Reformulates a string describing a model or certain keywords as Formula objects.

    Args:
        model_type (str or Formula): A formula containing all model terms.
        inputs (Inputs, optional): The inputs to be used in the formula. Defaults to None. If the model_type is a string describing a model type (e.g. "linear"), inputs must be provided to determine the formula. If the model_type is already a formula, inputs are not necessary and ignored if provided.
        rhs_only (bool): The function returns only the right hand side of the formula if set to True.

    Returns:
    A Formula object describing the model that was given as string or keyword.

    """
    # set maximum recursion depth to higher value
    recursion_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(2000)

    if isinstance(model_type, Formula):
        return model_type

    if model_type in [
        "linear",
        "linear-and-quadratic",
        "linear-and-interactions",
        "fully-quadratic",
    ]:
        if inputs is None:
            raise AssertionError(
                "Inputs must be provided if only a model type is given.",
            )
        continuous_inputs, categorical_inputs = represent_categories_as_by_their_states(
            inputs=inputs
        )
        if model_type == "linear":
            formula = linear_terms(
                inputs=Inputs(features=continuous_inputs + categorical_inputs)
            )

        # linear and interactions model
        elif model_type == "linear-and-quadratic":
            formula = linear_terms(
                inputs=Inputs(features=continuous_inputs + categorical_inputs)
            ) + quadratic_terms(inputs=Inputs(features=continuous_inputs))

        # linear and quadratic model
        elif model_type == "linear-and-interactions":
            formula = linear_terms(
                inputs=Inputs(features=continuous_inputs + categorical_inputs)
            ) + interactions_terms(
                continuous_inputs=Inputs(features=continuous_inputs),
                categorical_inputs=Inputs(features=categorical_inputs),
            )

        # fully quadratic model
        elif model_type == "fully-quadratic":
            formula = (
                linear_terms(
                    inputs=Inputs(features=continuous_inputs + categorical_inputs)
                )
                + interactions_terms(
                    continuous_inputs=Inputs(features=continuous_inputs),
                    categorical_inputs=Inputs(features=categorical_inputs),
                )
                + quadratic_terms(inputs=Inputs(features=continuous_inputs))
            )

        else:
            raise ValueError(
                f"Model type {model_type} is not supported. Supported model types are: "
                f"linear, linear-and-quadratic, linear-and-interactions, fully-quadratic.",
            )

    else:
        if inputs is not None:
            if len(inputs.get([CategoricalInput])) > 0:
                model_type = formula_str_to_fully_continuous(
                    formula_str=model_type,
                    inputs=inputs,
                )
        formula = model_type + "   "

    formula = Formula(formula[:-3])  # ty: ignore[abstract-class-instantiation]

    if rhs_only:
        if hasattr(formula, "rhs"):
            formula = formula.rhs

    # set recursion limit to old value
    sys.setrecursionlimit(recursion_limit)

    return formula


def convert_formula_to_string(
    domain: Domain,
    formula: Formula,
) -> str:
    """Converts a formula to a string.

    Args:
        domain (Domain): The domain that contain information about the input names.
        formula (Formula): A formula object that should be converted to a string. If
        the formula has both a left and right hand side, only the right hand side is
        considered.

    Returns:
        A string representation of the formula that can be evaluated using pytorch.

    """
    if hasattr(formula, "rhs"):
        formula = formula.rhs

    term_list = [str(term) for term in list(formula)]

    term_list_string = "torch.vstack(["
    for term in term_list:
        if term == "1":
            term_list_string += f"torch.ones_like({domain.inputs.get_keys()[0]}), "
        else:
            term_list_string += term.replace(":", "*") + ", "
    term_list_string += "]).T"

    return term_list_string


def linear_terms(
    inputs: Inputs,
) -> str:
    """Reformulates a string describing a linear-model or certain keywords as Formula objects.
        formula = model_type + "   "

    Args: inputs (Inputs): The inputs that should be used to build the linear model.

    Returns:
        A string describing the model that was given as string or keyword.

    """
    formula = "".join([input.key + " + " for input in inputs])
    return formula


def quadratic_terms(
    inputs: Inputs,
) -> str:
    """Reformulates a string describing a linear-and-quadratic model or certain keywords as Formula objects.

    Args: inputs (Inputs): The inputs that should be used to build the linear and quadratic model.

    Returns:
        A string describing the model that was given as string or keyword.

    """
    _inputs = list(inputs.get([ContinuousInput])) + [
        input for input in inputs.get([DiscreteInput]) if len(input.values) > 2
    ]

    formula = "".join(["{" + input.key + "**2} + " for input in _inputs])
    return formula


def interactions_terms(
    continuous_inputs: Inputs,
    categorical_inputs: Inputs,
) -> str:
    """Reformulates a string describing a linear-and-interactions model or certain keywords as Formula objects.

    Args: inputs (Inputs): The inputs that should be used to build the linear and interactions model.

    Returns:
        A string describing the model that was given as string or keyword.

    """
    inputs = continuous_inputs + categorical_inputs
    formula = ""
    for c in combinations(range(len(inputs)), 2):
        if not (
            (inputs.get_keys()[c[0]] in categorical_inputs.get_keys())
            and (inputs.get_keys()[c[1]] in categorical_inputs.get_keys())
        ):
            formula += inputs.get_keys()[c[0]] + ":" + inputs.get_keys()[c[1]] + " + "
    return formula


def n_zero_eigvals(
    domain: Domain,
    model_type: Union[str, Formula],
    epsilon=1e-7,
) -> int:
    """Determine the number of eigenvalues of the information matrix that are necessarily zero because of
    equality constraints.
    """
    # sample points (fulfilling the constraints)
    model_formula = get_formula_from_string(
        model_type=model_type,
        rhs_only=True,
        inputs=domain.inputs,
    )
    # Need enough samples so the information matrix rank is determined by
    # structural constraints (e.g. equality constraints), not by sampling luck.
    # Discrete inputs with few levels are especially prone to degenerate samples
    # at small N.
    N = 5 * len(model_formula) + 3

    sampler = RandomStrategy(data_model=RandomStrategyDataModel(domain=domain))
    X = sampler.ask(N)
    # compute eigenvalues of information matrix
    A = model_formula.get_model_matrix(X)
    eigvals = np.abs(np.linalg.eigvalsh(A.T @ A))

    return len(eigvals) - len(eigvals[eigvals > epsilon])


def _row_subset(A: sparse.coo_array, mask: np.ndarray) -> sparse.coo_array:
    """Select rows of a COO matrix by a boolean mask, returning COO."""
    return A.tocsr()[mask].tocoo()


def _linear_constraint_dicts(A: sparse.coo_array, lb, ub) -> List[dict]:
    """Old-style dict constraints for a (two-sided) linear constraint ``lb <= A x <= ub``.

    scipy single-sided convention: ``eq`` → ``g == 0``, ``ineq`` → ``g >= 0``.
    Each ``jac`` returns a (constant) ``coo_array``.
    """
    m = A.shape[0]
    lb = np.broadcast_to(np.asarray(lb, dtype=float), (m,))
    ub = np.broadcast_to(np.asarray(ub, dtype=float), (m,))
    out: List[dict] = []
    eq = np.isclose(lb, ub) & np.isfinite(lb)
    if eq.any():  # A x = b
        Ae, be = _row_subset(A, eq), lb[eq]
        out.append(
            {
                "type": "eq",
                "fun": (lambda x, Ae=Ae, be=be: Ae @ x - be),
                "jac": (lambda x, Ae=Ae: Ae),
            }
        )
    up = np.isfinite(ub) & ~eq  # A x <= ub  ->  ub - A x >= 0
    if up.any():
        Au, bu = _row_subset(A, up), ub[up]
        Au_neg = -Au
        out.append(
            {
                "type": "ineq",
                "fun": (lambda x, Au=Au, bu=bu: bu - Au @ x),
                "jac": (lambda x, Au_neg=Au_neg: Au_neg),
            }
        )
    lo = np.isfinite(lb) & ~eq  # A x >= lb  ->  A x - lb >= 0
    if lo.any():
        Al, bl = _row_subset(A, lo), lb[lo]
        out.append(
            {
                "type": "ineq",
                "fun": (lambda x, Al=Al, bl=bl: Al @ x - bl),
                "jac": (lambda x, Al=Al: Al),
            }
        )
    return out


def _nonlinear_constraint_dicts(fun: "ConstraintWrapper", lb, ub) -> List[dict]:
    """Old-style dict constraint(s) for a nonlinear constraint, with a coo ``jac``
    from ``fun.jacobian_coo``. DoE nonlinear constraints are single-sided
    (equality ``g == b`` or upper-sided inequality ``g <= ub``)."""
    lb = np.atleast_1d(np.asarray(lb, dtype=float))
    ub = np.atleast_1d(np.asarray(ub, dtype=float))
    if np.all(np.isclose(lb, ub)):  # g(x) = b
        return [
            {
                "type": "eq",
                "fun": (lambda x, fun=fun, b=lb: np.atleast_1d(fun(x)) - b),
                "jac": (lambda x, fun=fun: fun.jacobian_coo(x)),
            }
        ]
    # g(x) <= ub  ->  ub - g(x) >= 0
    return [
        {
            "type": "ineq",
            "fun": (lambda x, fun=fun, ub=ub: ub - np.atleast_1d(fun(x))),
            "jac": (lambda x, fun=fun: -fun.jacobian_coo(x)),
        }
    ]


def constraints_as_scipy_constraints(
    domain: Domain,
    n_experiments: int,
    ignore_nchoosek: bool = True,
) -> List[dict]:
    """Formulate bofire constraints as scipy old-style **dict** constraints with a
    **sparse (coo) Jacobian**: ``{"type": "eq"|"ineq", "fun": ..., "jac": -> coo_array}``.

    This is the single representation used by all solver backends: it is consumed
    directly (sparse) by ``cyipopt.minimize_ipopt`` and ``pounce.minimize``, and
    densified on the fly for scipy/SLSQP (which needs a dense jac — see
    ``_densify_jacobians``). scipy's single-sided convention applies: ``eq`` means
    ``g(x) == 0`` and ``ineq`` means ``g(x) >= 0``.

    Args:
        domain (Domain): Domain whose constraints should be formulated.
        n_experiments (int): Number of experiments evaluated together.
        ignore_nchoosek (bool): NChooseK constraints are ignored if True. Default True.

    Returns:
        A list of dict constraints corresponding to the domain's constraints.
    """
    constraints: List[dict] = []
    for c in domain.constraints:
        if isinstance(
            c,
            (
                LinearEqualityConstraint,
                LinearInequalityConstraint,
                InterpointEqualityConstraint,
            ),
        ):
            A, lb, ub = get_constraint_function_and_bounds(c, domain, n_experiments)
            A_coo = sparse.coo_array(np.atleast_2d(np.asarray(A, dtype=float)))
            constraints.extend(_linear_constraint_dicts(A_coo, lb, ub))

        elif isinstance(
            c, (NonlinearEqualityConstraint, NonlinearInequalityConstraint)
        ):
            fun, lb, ub = get_constraint_function_and_bounds(c, domain, n_experiments)
            constraints.extend(_nonlinear_constraint_dicts(fun, lb, ub))

        elif isinstance(c, NChooseKConstraint):
            if not ignore_nchoosek:
                fun, lb, ub = get_constraint_function_and_bounds(
                    c, domain, n_experiments
                )
                constraints.extend(_nonlinear_constraint_dicts(fun, lb, ub))

        else:
            raise NotImplementedError(f"No implementation for this constraint: {c}")

    return constraints


def get_constraint_function_and_bounds(
    c: Constraint,
    domain: Domain,
    n_experiments: int,
) -> List:
    """Returns the function definition and bounds for a given constraint and domain.

    Args:
        c (Constraint): Constraint for which the constraint matrix should be determined.
        domain (Domain): Domain for which the constraint matrix should be determined.
        n_experiments (int): Number of experiments for which the constraint matrix should be determined.

    Returns:
        A list containing the constraint defining function and the lower and upper bounds.

    """
    D = len(domain.inputs)

    if isinstance(c, LinearEqualityConstraint) or isinstance(
        c,
        LinearInequalityConstraint,
    ):
        # write constraint as matrix
        lhs = {
            c.features[i]: c.coefficients[i] / np.linalg.norm(c.coefficients)
            for i in range(len(c.features))
        }
        row = np.zeros(D)
        for i, name in enumerate(domain.inputs.get_keys()):
            if name in lhs:
                row[i] = lhs[name]

        A = np.zeros(shape=(n_experiments, D * n_experiments))
        for i in range(n_experiments):
            A[i, i * D : (i + 1) * D] = row

        # write upper/lower bound as vector
        lb = -np.inf * np.ones(n_experiments)
        ub = np.ones(n_experiments) * (c.rhs / np.linalg.norm(c.coefficients))
        if isinstance(c, LinearEqualityConstraint):
            lb = np.ones(n_experiments) * (c.rhs / np.linalg.norm(c.coefficients))

        return [A, lb, ub]

    if isinstance(c, NonlinearEqualityConstraint) or isinstance(
        c,
        NonlinearInequalityConstraint,
    ):
        # define constraint evaluation (and gradient if provided)
        fun = ConstraintWrapper(
            constraint=c,
            domain=domain,
            n_experiments=n_experiments,
        )

        # write upper/lower bound as vector
        lb = -np.inf * np.ones(n_experiments)
        ub = np.zeros(n_experiments)
        if isinstance(c, NonlinearEqualityConstraint):
            lb = np.zeros(n_experiments)

        return [fun, lb, ub]

    if isinstance(c, NChooseKConstraint):
        # define constraint evaluation (and gradient if provided)
        fun = ConstraintWrapper(
            constraint=c,
            domain=domain,
            n_experiments=n_experiments,
        )

        # write upper/lower bound as vector
        lb = -np.inf * np.ones(n_experiments)
        ub = np.zeros(n_experiments)

        return [fun, lb, ub]

    if isinstance(c, InterpointEqualityConstraint):
        # write lower/upper bound as vector
        multiplicity = c.multiplicity or len(domain.inputs)
        n_batches = int(np.ceil(n_experiments / multiplicity))
        lb = np.zeros(n_batches * (multiplicity - 1))
        ub = np.zeros(n_batches * (multiplicity - 1))

        # write constraint as matrix
        feature_idx = 0
        if c.feature not in domain.inputs.get_keys():
            raise ValueError(f"Feature {c.feature} is not part of the domain {domain}.")
        for i, name in enumerate(domain.inputs.get_keys()):
            if name == c.feature:
                feature_idx = i

        A = np.zeros(shape=(n_batches * (multiplicity - 1), D * n_experiments))
        for batch in range(n_batches):
            for i in range(multiplicity - 1):
                if batch * multiplicity + i + 2 <= n_experiments:
                    A[
                        batch * (multiplicity - 1) + i,
                        batch * multiplicity * D + feature_idx,
                    ] = 1.0
                    A[
                        batch * (multiplicity - 1) + i,
                        (batch * multiplicity + i + 1) * D + feature_idx,
                    ] = -1.0

        # remove overflow in last batch
        if (n_experiments % multiplicity) != 0:
            n_overflow = multiplicity - (n_experiments % multiplicity)
            A = A[:-n_overflow, :]
            lb = lb[:-n_overflow]
            ub = ub[:-n_overflow]

        return [A, lb, ub]

    raise NotImplementedError(f"No implementation for this constraint: {c}")


class ConstraintWrapper:
    """Wrapper for nonlinear constraints."""

    def __init__(
        self,
        constraint: Constraint,
        domain: Domain,
        n_experiments: int = 0,
    ) -> None:
        """Args:
        constraint (Constraint): constraint to be called
        domain (Domain): Domain the constraint belongs to
        """
        self.constraint = constraint
        self.names = domain.inputs.get_keys()
        self.D = len(domain.inputs)
        self.n_experiments = n_experiments
        if constraint.features is None:
            raise ValueError(
                f"The features attribute of constraint {constraint} is not set, but has to be set.",
            )
        self.constraint_feature_indices = np.searchsorted(
            self.names,
            self.constraint.features,
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Call constraint with flattened numpy array."""
        x = pd.DataFrame(x.reshape(len(x) // self.D, self.D), columns=self.names)  # ty: ignore[invalid-assignment]
        violation = self.constraint(x).to_numpy(copy=True)
        violation[np.abs(violation) < 0] = 0
        return violation

    def jacobian_coo(self, x: np.ndarray) -> sparse.coo_array:
        """Constraint Jacobian as a ``scipy.sparse.coo_array`` of shape
        ``(n_experiments, D * n_experiments)``.

        Block-diagonal: only the constraint's feature columns of each
        experiment's block are nonzero. The entries are the structural
        nonzeros, kept even where their value is 0, so the sparsity pattern
        stays fixed between iterations.
        """
        xdf = pd.DataFrame(x.reshape(len(x) // self.D, self.D), columns=self.names)
        gradient_compressed = self.constraint.jacobian(xdf).to_numpy()
        n_feat = len(self.constraint_feature_indices)
        rows = np.repeat(np.arange(self.n_experiments), n_feat)
        cols = np.repeat(self.D * np.arange(self.n_experiments), n_feat).reshape(
            (self.n_experiments, n_feat)
        )
        cols = (cols + self.constraint_feature_indices).flatten()
        return sparse.coo_array(
            (gradient_compressed.flatten(), (rows, cols)),
            shape=(self.n_experiments, self.D * self.n_experiments),
        )


def sample_starting_designs(
    domain: Domain,
    n_experiments: int,
    n_designs: int = 1,
    seed: Optional[int] = None,
) -> list[tuple[np.ndarray, list[tuple[float, float]]]]:
    """Draws random starting designs and the bounds they are solved within.

    Every experiment gets a set of active features drawn uniformly from those
    that satisfy the NChooseK constraints and the `allow_zero` inputs, avoiding
    repeats within a design as `ActiveSetSampler.sample(distinct=True)` does: its
    inactive zeroable inputs get the bounds `(0, 0)`, its active ones keep their
    bounds.
    Its starting point satisfies these bounds and, where possible, the linear and
    nonlinear constraints. Each design is drawn from its own seed derived from
    `seed`, so the first design does not depend on `n_designs`.

    Args:
        domain: Domain with only continuous inputs.
        n_experiments: Number of experiments per design.
        n_designs: Number of designs.
        seed: Random seed. Defaults to `None` (not reproducible).

    Returns:
        Per design, the flattened starting point and the bounds of every variable,
        both experiment by experiment in the order of `domain.inputs`.

    Raises:
        ValueError: If the domain contains non-continuous inputs, if the NChooseK
            constraints contradict each other, or if no set of active features
            satisfies the linear constraints.
    """
    # Bounds are built per continuous input, but starting points cover all
    # inputs. Only a fully continuous domain keeps the two aligned.
    if len(domain.inputs.get(ContinuousInput)) != len(domain.inputs):
        raise ValueError(
            "sample_starting_designs expects a fully continuous domain. "
            "Discrete and categorical inputs must be relaxed to continuous "
            "variables first, as DoEStrategy does via create_continuous_domain."
        )
    sampler = ActiveSetSampler(domain)
    designs = []
    for design_seed in np.random.SeedSequence(seed).spawn(n_designs):
        set_seed, *point_seeds = design_seed.generate_state(n_experiments + 1)
        sets = sampler.sample(n=n_experiments, seed=int(set_seed), distinct=True)
        x0 = np.empty((n_experiments, len(domain.inputs)))
        # one sampling call for all experiments that share an active set
        for active, point_seed in zip(dict.fromkeys(sets), point_seeds):
            rows = [i for i, other in enumerate(sets) if other == active]
            x0[rows] = _sample_points(
                sampler.pinned_domain(active), len(rows), int(point_seed)
            )
        bounds = [bound for active in sets for bound in sampler.bounds(active)]
        designs.append((x0.flatten(), bounds))
    return designs


def _sample_points(domain: Domain, n: int, seed: int) -> np.ndarray:
    """`n` random points of `domain`, rows in the order of `domain.inputs`.

    The random walk is kept short: the points only start the solver, and its
    result does not improve with a longer walk. Falls back to uniform points
    within the input bounds, ignoring the constraints, if `RandomStrategy` cannot
    sample the domain.
    """
    try:
        points = RandomStrategy.make(
            domain=domain, seed=seed, n_burnin=100, n_thinning=4
        ).ask(n, raise_validation_error=False)
    except Exception as e:
        warnings.warn(
            f"Random sampling of the starting designs failed ({e}); sampling "
            "uniformly within the input bounds instead, ignoring the constraints.",
            UserWarning,
        )
        points = domain.inputs.sample(n=n, seed=seed)
    return points[domain.inputs.get_keys()].to_numpy()


# BoFire's settings for pounce's limited-memory (L-BFGS) path. An explicit
# ``mu_strategy`` also disables pounce's default-on fallback re-solve; the
# acceptable-level exit needs both a small error and a small relative change of
# the objective, so objectives of small magnitude (I-, E-optimality) are not cut
# short. Overridable via ``optimizer_options``.
POUNCE_DOE_DEFAULTS = {
    "mu_strategy": "adaptive",
    "acceptable_tol": 1e-3,
    "acceptable_iter": 5,
    "acceptable_obj_change_tol": 1e-6,
    # The acceptable exit may otherwise stop at a constraint violation up to
    # 1e-2 (Ipopt's default); keep it within the tolerance find_local_max
    # validates the design with.
    "acceptable_constr_viol_tol": 1e-4,
}

OPTIMIZERS = get_args(DoEOptimizer)


# Constraints are scipy dict constraints with a sparse ``jac``. Dicts are the only
# format that stays sparse for both interior-point backends:
# ``cyipopt.minimize_ipopt`` densifies ``LinearConstraint`` and
# ``NonlinearConstraint`` objects, and ``pounce.minimize`` accepts nonlinear
# constraints only as dicts. SLSQP rejects sparse dict Jacobians, hence
# ``_densify_jacobians``. Dropping SLSQP removes ``_densify_jacobians``; dropping
# cyipopt removes ``_ipopt_method`` and lets linear constraints become
# ``LinearConstraint`` objects. Nonlinear constraints stay dicts until pounce
# accepts ``NonlinearConstraint``.
def _densify_jacobians(constraints: List[dict]) -> List[dict]:
    """Return copies of the dict constraints with their sparse ``jac`` densified.

    SLSQP rejects sparse Jacobians in dict constraints.
    """

    def densify(jac):
        def wrapped(x, jac=jac):
            J = jac(x)
            return J.toarray() if sparse.issparse(J) else np.asarray(J)

        return wrapped

    return [{**c, "jac": densify(c["jac"])} for c in constraints]


def _scipy_options(optimizer_options: dict) -> dict:
    """Map Ipopt-style option names to scipy.optimize names. A scipy-style
    ``maxiter`` takes precedence over ``max_iter``, which ``find_local_max``
    always sets as a default."""
    options: dict = {}
    if optimizer_options:
        if "max_iter" in optimizer_options:
            options["maxiter"] = optimizer_options["max_iter"]
        if "maxiter" in optimizer_options:
            options["maxiter"] = optimizer_options["maxiter"]
        if "print_level" in optimizer_options:
            options["disp"] = bool(optimizer_options["print_level"])
    return options


def _check_optimizer(optimizer: str) -> None:
    """Raise if ``optimizer`` is unknown or its backend is not installed."""
    if optimizer not in OPTIMIZERS:
        raise ValueError(
            f"Unknown optimizer {optimizer!r}; choose one of {', '.join(OPTIMIZERS)}."
        )
    if optimizer == "pounce" and not POUNCE_AVAILABLE:
        raise ImportError(
            "optimizer='pounce' requires pounce. Install it via "
            "`pip install pounce-solver` (included in `bofire[optimization]`), or "
            "choose optimizer='scipy'."
        )
    if optimizer == "ipopt" and not CYIPOPT_AVAILABLE:
        raise ImportError(
            "optimizer='ipopt' requires cyipopt. Install it via "
            "`conda install -c conda-forge cyipopt`, or use the default "
            "optimizer='pounce'."
        )


def _ipopt_method(
    fun,
    x0,
    args=(),
    jac=None,
    hess=None,
    hessp=None,
    bounds=None,
    constraints=(),
    callback=None,
    **options,
):
    """``cyipopt.minimize_ipopt`` with the signature of a
    ``scipy.optimize.minimize`` custom method, which passes options as keyword
    arguments rather than as one ``options`` dict."""
    from cyipopt import minimize_ipopt  # ty: ignore[import-not-found]

    return minimize_ipopt(
        fun,
        x0,
        args=args,
        jac=jac,
        hess=hess,
        hessp=hessp,
        bounds=bounds,
        constraints=constraints,
        callback=callback,
        options=options,
    )


def _solve(
    objective_function: Objective,
    x0: np.ndarray,
    bounds: List[Tuple[float, float]],
    constraints: Optional[List[dict]],
    optimizer: str = DEFAULT_DOE_OPTIMIZER,
    optimizer_options: Optional[dict] = None,
    callback: Optional[AskProgressCallback] = None,
) -> opt.OptimizeResult:
    """Minimize the objective over the given bounds and constraints.

    Every backend runs through ``scipy.optimize.minimize`` with the same
    problem: the objective and its gradient, per-variable bounds, and the dict
    constraints from ``constraints_as_scipy_constraints``, whose ``jac`` returns
    a sparse ``coo_array``. scipy hands bounds and constraints unchanged to a
    callable ``method``, so the Jacobians stay sparse for pounce and cyipopt.

    - ``"pounce"``: ``method=pounce.minimize``, with ``POUNCE_DOE_DEFAULTS``
      underneath ``optimizer_options``.
    - ``"ipopt"``: ``method=_ipopt_method`` (cyipopt).
    - ``"scipy"``: ``method="SLSQP"`` with the Jacobians densified; Ipopt-style
      ``max_iter``/``print_level`` are translated.

    Args:
        objective_function: Objective providing ``evaluate``/``evaluate_jacobian``.
        x0: Initial guess (flattened design).
        bounds: Per-variable ``(lower, upper)`` bounds.
        constraints: dict constraints (``constraints_as_scipy_constraints`` output).
        optimizer: ``"pounce"``, ``"ipopt"`` or ``"scipy"``.
        optimizer_options: options forwarded to the chosen backend.
        callback: Called with an `AskProgressData` once per solver iteration
            (pounce also reports the starting point). Not supported with
            ``"ipopt"``, which warns and ignores it.

    Returns:
        The backend's ``OptimizeResult``; ``x`` is the flattened design.

    Raises:
        ValueError: If ``optimizer`` is unknown.
        ImportError: If the backend for ``optimizer`` is not installed.
    """
    _check_optimizer(optimizer)
    options = dict(optimizer_options or {})
    constraints = constraints or []
    if optimizer == "pounce":
        from pounce import minimize as method

        options = {**POUNCE_DOE_DEFAULTS, **options}
    elif optimizer == "ipopt":
        method = _ipopt_method
        if callback is not None:
            # cyipopt.minimize_ipopt raises on a callback and has no other
            # per-iteration hook.
            warnings.warn(
                "Progress is not reported with optimizer='ipopt'; use 'pounce' or "
                "'scipy' to receive progress callbacks.",
                UserWarning,
                stacklevel=2,
            )
            callback = None
    else:
        method = "SLSQP"
        constraints = _densify_jacobians(constraints)
        options = _scipy_options(options)

    return opt.minimize(
        objective_function.evaluate,
        x0,
        jac=objective_function.evaluate_jacobian,
        bounds=bounds,
        constraints=constraints,
        method=method,
        options=options,
        callback=None if callback is None else scipy_progress_callback(callback),
    )


def _minimize(
    objective_function: Objective,
    x0: np.ndarray,
    bounds: List[Tuple[float, float]],
    constraints: Optional[List[dict]],
    optimizer: str = DEFAULT_DOE_OPTIMIZER,
    optimizer_options: Optional[dict] = None,
    callback: Optional[AskProgressCallback] = None,
) -> np.ndarray:
    """Like ``_solve``, but return only the optimized flattened design."""
    return _solve(
        objective_function,
        x0=x0,
        bounds=bounds,
        constraints=constraints,
        optimizer=optimizer,
        optimizer_options=optimizer_options,
        callback=callback,
    ).x
