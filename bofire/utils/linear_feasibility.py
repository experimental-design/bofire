from typing import Iterable

import numpy as np
import scipy.optimize as opt

from bofire.data_models.constraints.api import (
    LinearEqualityConstraint,
    LinearInequalityConstraint,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import ContinuousInput


# Same order of magnitude as HiGHS' default primal feasibility tolerance.
FEASIBILITY_TOLERANCE = 1e-7


def is_linearly_feasible_system(
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    bounds: np.ndarray,
) -> bool:
    """Check whether one point within ``bounds`` satisfies all linear rows.

    The rows are ``a_eq @ x == b_eq`` and ``a_ub @ x <= b_ub``; either set may
    have zero rows. Each row is first checked on its own against the interval
    it can attain within the bounds. A joint linear program is solved only when
    there are several rows, since individually attainable rows can still
    contradict one another.

    Args:
        a_eq: Equality coefficients, shape ``(n_eq, n_features)``.
        b_eq: Equality right-hand sides, shape ``(n_eq,)``.
        a_ub: Inequality coefficients, shape ``(n_ub, n_features)``.
        b_ub: Inequality upper bounds, shape ``(n_ub,)``.
        bounds: Lower and upper bound per feature, shape ``(n_features, 2)``.

    Returns:
        True if a feasible point exists, False if infeasibility is proven.

    Raises:
        RuntimeError: When the solver fails for a reason other than proven
            infeasibility.
    """
    n_eq = len(b_eq)
    rhs = np.concatenate([b_eq, b_ub])
    if len(rhs) == 0:
        return True
    matrix = np.vstack([a_eq, a_ub])

    # Positive terms are smallest at lower bounds; negative terms at upper bounds.
    # Separating them gives each row's attainable minimum and maximum.
    positive = np.maximum(matrix, 0)
    negative = np.minimum(matrix, 0)
    minimum = positive @ bounds[:, 0] + negative @ bounds[:, 1]
    maximum = positive @ bounds[:, 1] + negative @ bounds[:, 0]
    # Inequalities need minimum <= rhs; equalities also need maximum >= rhs.
    if np.any(minimum > rhs + FEASIBILITY_TOLERANCE) or np.any(
        maximum[:n_eq] < rhs[:n_eq] - FEASIBILITY_TOLERANCE
    ):
        return False
    if len(rhs) == 1:
        return True

    # A zero objective asks only whether one point satisfies all rows together.
    result = opt.linprog(
        c=np.zeros(len(bounds)),
        A_eq=a_eq if n_eq else None,
        b_eq=b_eq if n_eq else None,
        A_ub=a_ub if len(b_ub) else None,
        b_ub=b_ub if len(b_ub) else None,
        bounds=bounds,
        method="highs",
    )
    if result.success:
        return True
    if result.status == 2:
        return False
    # Only proven infeasibility (status 2) may reject a candidate; numerical or
    # solver failures must not silently shrink the search.
    raise RuntimeError(
        f"Linear feasibility check failed: {result.message} (status {result.status})."
    )


def is_linearly_feasible(domain: Domain, zeroed_keys: Iterable[str] = ()) -> bool:
    """Check the input bounds and linear constraints of a domain for feasibility.

    Only the intrapoint linear equality and inequality constraints over the
    continuous inputs are considered; discrete and categorical inputs are
    ignored, so mixed domains are supported. Nonlinear and interpoint
    constraints are not checked.

    Args:
        domain: Domain to check. It is not modified.
        zeroed_keys: Keys of continuous inputs that are pinned to zero, which
            overrides their bounds.

    Returns:
        True if a point within the bounds satisfies all linear constraints,
        False if infeasibility is proven.

    Raises:
        RuntimeError: When the solver fails for a reason other than proven
            infeasibility.
    """
    keys = domain.inputs.get_keys(ContinuousInput)
    index = {key: i for i, key in enumerate(keys)}
    bounds = np.array(
        [feat.bounds for feat in domain.inputs.get(ContinuousInput)], dtype=float
    ).reshape(-1, 2)
    for key in zeroed_keys:
        bounds[index[key]] = 0.0

    equalities: list[tuple[np.ndarray, float]] = []
    inequalities: list[tuple[np.ndarray, float]] = []
    constraints = domain.constraints.get(
        [LinearEqualityConstraint, LinearInequalityConstraint]
    )
    for constraint in constraints:
        assert isinstance(
            constraint, (LinearEqualityConstraint, LinearInequalityConstraint)
        )
        # Unit-norm rows make the absolute tolerance independent of the scale
        # in which a constraint is written.
        norm = np.linalg.norm(constraint.coefficients)
        row = np.zeros(len(keys))
        for key, coefficient in zip(constraint.features, constraint.coefficients):
            row[index[key]] = coefficient / norm
        target = (
            equalities
            if isinstance(constraint, LinearEqualityConstraint)
            else inequalities
        )
        target.append((row, constraint.rhs / norm))

    def stack(
        collected: list[tuple[np.ndarray, float]],
    ) -> tuple[np.ndarray, np.ndarray]:
        matrix = np.array([row for row, _ in collected], dtype=float)
        return (
            matrix.reshape(-1, len(keys)),
            np.array([rhs for _, rhs in collected], dtype=float),
        )

    a_eq, b_eq = stack(equalities)
    a_ub, b_ub = stack(inequalities)
    return is_linearly_feasible_system(a_eq, b_eq, a_ub, b_ub, bounds)
