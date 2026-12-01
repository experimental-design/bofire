import warnings
from itertools import count
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from formulaic import Formula

from bofire.data_models.constraints.api import (
    ConstraintNotFulfilledError,
    NonlinearConstraint,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.strategies.api import RandomStrategy as RandomStrategyDataModel
from bofire.data_models.strategies.doe import DEFAULT_DOE_OPTIMIZER
from bofire.strategies.doe.objective import Objective
from bofire.strategies.doe.utils import (
    _build_nchoosek_combined_patterns,
    _minimize,
    constraints_as_scipy_constraints,
    nchoosek_constraints_as_bounds,
)
from bofire.strategies.progress import AskProgressCallback, AskProgressData
from bofire.strategies.random import RandomStrategy


def find_local_max(
    domain: Domain,
    objective_function: Objective,
    optimizer_options: Optional[Dict] = None,
    fixed_experiments: Optional[pd.DataFrame] = None,
    partially_fixed_experiments: Optional[pd.DataFrame] = None,
    optimizer: str = DEFAULT_DOE_OPTIMIZER,
    seed: Optional[int] = None,
    callback: Optional[AskProgressCallback] = None,
    n_restarts: int = 1,
) -> pd.DataFrame:
    """Function computing an optimal design for a given domain and model.

    Args:
        domain: domain containing the inputs and constraints.
        objective_function: The function defining the objective of the optimizattion.
        optimizer_options: options forwarded to the solver, overriding the defaults
            ``max_iter=500`` and ``print_level=0``. Ipopt options for "pounce" and
            "ipopt"; for "scipy" only ``max_iter`` and ``print_level`` are used.
        fixed_experiments : dataframe containing experiments that will be definitely part of the design.
            Values are set before the optimization.
        partially_fixed_experiments: dataframe containing (some) fixed variables for experiments.
            Values are set before the optimization. Within one experiment not all variables need to be fixed.
            Variables can be fixed to one value or can be set to a range by setting a tuple with lower and upper bound
            Non-fixed variables have to be set to None or nan.
        optimizer: NLP solver: "pounce" (default), "ipopt" (requires cyipopt) or
            "scipy" (SLSQP).
        seed: Random seed for sampling the starting designs. Defaults to None, in
            which case the starts are not reproducible.
        callback: Called with an `AskProgressData` once per iteration of the
            solver; ``step`` counts on across restarts.
        n_restarts: Number of solves from independent random starting designs.
            The design with the best objective among those that lie in the domain
            is returned; if none does, the best one overall.

    Returns:
        A pd.DataFrame object containing the best found input for the experiments. In general, this is only a
        local optimum.

    """
    #
    # Checks and preparation steps
    #
    n_experiments = objective_function.n_experiments
    if partially_fixed_experiments is not None:
        # check if partially fixed experiments are valid
        check_partially_fixed_experiments(
            domain,
            n_experiments,
            partially_fixed_experiments,
        )
        # no columns from partially fixed experiments which are not in the domain
        partially_fixed_experiments = partially_fixed_experiments[
            domain.inputs.get_keys()
        ]

    if fixed_experiments is not None:
        # check if  fixed experiments are valid
        check_fixed_experiments(domain, n_experiments, fixed_experiments)
        # no columns from fixed experiments which are not in the domain
        fixed_experiments = fixed_experiments[domain.inputs.get_keys()]

    if (partially_fixed_experiments is not None) and (fixed_experiments is not None):
        # check if partially fixed experiments and fixed experiments are valid
        check_partially_and_fully_fixed_experiments(
            domain,
            n_experiments,
            fixed_experiments,
            partially_fixed_experiments,
        )

    # warn user about usage of nonlinear constraints
    if domain.constraints:
        if np.any([isinstance(c, NonlinearConstraint) for c in domain.constraints]):
            warnings.warn(
                "Nonlinear constraints were detected. Not all features and checks are supported for this type of constraints. \
                Using them can lead to unexpected behaviour. Please make sure to provide jacobians for nonlinear constraints.",
                UserWarning,
            )

    # write constraints as scipy constraints
    constraints = constraints_as_scipy_constraints(
        domain,
        n_experiments,
        ignore_nchoosek=True,
    )

    # NChooseK constraints become bounds pinning inputs to zero; every restart
    # draws a new assignment of the feasible patterns to the experiments
    nchoosek_patterns = _build_nchoosek_combined_patterns(domain)
    rng = np.random.default_rng(seed)

    if fixed_experiments is not None:
        fixed_experiments.sort_index(axis=1, inplace=True)
        domain.validate_candidates(fixed_experiments, only_inputs=True)
        fixed_values = fixed_experiments.values.flatten()

    # set optimizer options (Ipopt-style defaults; mapped to scipy names internally)
    _options = {"max_iter": 500, "print_level": 0, **(optimizer_options or {})}
    if _options.get("print_level", 0) > 12:
        _options["print_level"] = 0

    if callback is not None:
        callback = _continuous_steps(callback)

    #
    # Solve from every starting design and keep the best
    #
    designs = []
    for x0 in _sample_starting_designs(domain, n_experiments, n_restarts, seed):
        bounds = nchoosek_constraints_as_bounds(
            domain, n_experiments, rng=rng, patterns=nchoosek_patterns
        )
        if fixed_experiments is not None:
            bounds[: len(fixed_values)] = [(val, val) for val in fixed_values]
            x0[: len(fixed_values)] = fixed_values
        bounds, x0 = partially_fix_experiment(
            bounds,
            fixed_experiments,
            n_experiments,
            partially_fixed_experiments,
            x0,
        )
        x = _minimize(
            objective_function=objective_function,
            x0=x0,
            bounds=bounds,
            constraints=constraints,
            optimizer=optimizer,
            optimizer_options=_options,
            callback=callback,
        )
        design = pd.DataFrame(
            x.reshape(n_experiments, len(domain.inputs)),
            columns=domain.inputs.get_keys(),
            index=[f"exp{i}" for i in range(n_experiments)],
        )
        designs.append(
            (not _is_feasible(domain, design), objective_function.evaluate(x), design)
        )

    infeasible, _, design = min(designs, key=lambda d: (d[0], d[1]))
    if infeasible:
        warnings.warn(
            "Some points do not lie inside the domain or violate constraints. Please check if the \
                results lie within your tolerance.",
            UserWarning,
        )

    return design


def _sample_starting_designs(
    domain: Domain, n_experiments: int, n_restarts: int, seed: Optional[int]
) -> List[np.ndarray]:
    """Draws ``n_restarts`` flattened random designs of ``n_experiments`` each.

    The first design does not depend on ``n_restarts``.
    """
    try:
        sampler = RandomStrategy(
            data_model=RandomStrategyDataModel(domain=domain, seed=seed)
        )
        return [
            sampler.ask(n_experiments, raise_validation_error=False)
            .to_numpy()
            .flatten()
            for _ in range(n_restarts)
        ]
    except Exception as e:
        warnings.warn(str(e))
        warnings.warn(
            "Sampling failed. Falling back to uniform sampling on input domain.\
                      Providing a custom sampling strategy compatible with the problem can \
                      possibly improve performance.",
        )
    rng = np.random.default_rng(seed)
    seeds = [seed] + [int(s) for s in rng.integers(2**31, size=n_restarts - 1)]
    return [
        domain.inputs.sample(n=n_experiments, seed=s).to_numpy().flatten()
        for s in seeds
    ]


def _is_feasible(domain: Domain, design: pd.DataFrame) -> bool:
    """Whether all points of ``design`` lie in the domain and fulfill its
    constraints, up to a tolerance of 1e-4."""
    try:
        domain.validate_candidates(
            candidates=design.apply(lambda x: np.round(x, 8)),
            only_inputs=True,
            tol=1e-4,
        )
    except (ValueError, ConstraintNotFulfilledError):
        return False
    return True


def _continuous_steps(callback: AskProgressCallback) -> AskProgressCallback:
    """Wraps ``callback`` so that ``step`` counts on across several solves."""
    steps = count(1)

    def relay(data: AskProgressData) -> None:
        callback(AskProgressData(step=next(steps), value=data.value))

    return relay


def partially_fix_experiment(
    bounds: list,
    fixed_experiments: Union[pd.DataFrame, None],
    n_experiments: int,
    partially_fixed_experiments: Union[pd.DataFrame, None],
    x0: np.ndarray,
) -> Tuple[List, np.ndarray]:
    """Fixes some variables for experiments. Within one experiment not all variables need to be fixed.
    Variables can be fixed to one value or can be set to a range by setting a tuple with lower and upper bound
    Non-fixed variables have to be set to None or nan. Will also fix the experiments provided in fixed_experiments

    Args:
        bounds (list): current bounds
        fixed_experiments (pd.Dataframe): experiments which are guaranteed to be part of the design and are fully fixed
        n_experiments (int): number of experiments
        partially_fixed_experiments (pd.Dataframe): experiments which are partially fixed
        x0: initial guess

    Returns: Tuple of list and pd.Dataframe containing the new bounds for each variable and an adapted initial guess
        which comply with the bounds

    """
    shift = 0
    if partially_fixed_experiments is not None:
        partially_fixed_experiments.sort_index(axis=1, inplace=True)
        if fixed_experiments is not None:
            if (
                len(fixed_experiments) + len(partially_fixed_experiments)
                > n_experiments
            ):
                raise AttributeError(
                    "Number of fixed experiments and partially fixed experiments exceeds the number of total "
                    "experiments",
                )
            shift = len(fixed_experiments)

        shift = shift * len(partially_fixed_experiments.columns)
        for i, val in enumerate(np.array(partially_fixed_experiments.values).flatten()):
            index = shift + i
            if type(val) is tuple:
                bounds[index] = (val[0], val[1])
                x0[index] = val[0]
            elif val is not None and not np.isnan(val):
                bounds[index] = (val, val)
                x0[index] = val
    return bounds, x0


def check_fixed_experiments(
    domain: Domain,
    n_experiments: int,
    fixed_experiments: pd.DataFrame,
) -> None:
    """Checks if the shape of the fixed experiments is correct and if the number of fixed experiments is valid
    Args:
        domain (Domain): domain defining the input variables used for the check.
        n_experiments (int): total number of experiments in the design that fixed_experiments are part of.
        fixed_experiments (pd.DataFrame): fixed experiment proposals to be checked.
    """
    n_fixed_experiments = len(fixed_experiments.index)

    if n_fixed_experiments >= n_experiments:
        raise ValueError(
            "For starting the optimization the total number of experiments must be larger that the number of fixed experiments.",
        )

    domain.validate_candidates(
        candidates=fixed_experiments,
        only_inputs=True,
    )


def check_partially_fixed_experiments(
    domain: Domain,
    n_experiments: int,
    partially_fixed_experiments: pd.DataFrame,
) -> None:
    n_partially_fixed_experiments = len(partially_fixed_experiments.index)

    # for partially fixed experiments only check if all inputs are part of the domain
    if not all(
        key in partially_fixed_experiments.columns for key in domain.inputs.get_keys()
    ):
        raise ValueError(
            "Domain contains inputs that are not part of partially fixed experiments. Every input must be present as a column.",
        )

    if n_partially_fixed_experiments > n_experiments:
        warnings.warn(
            UserWarning(
                "The number of partially fixed experiments exceeds the amount "
                "of the overall count of experiments. Partially fixed experiments may be cut off",
            ),
        )


def check_partially_and_fully_fixed_experiments(
    domain: Domain,
    n_experiments: int,
    fixed_experiments: pd.DataFrame,
    partially_fixed_experiments: pd.DataFrame,
) -> None:
    """Checks if the shape of the fixed experiments is correct and if the number of fixed experiments is valid
    Args:
        domain (Domain): domain defining the input variables used for the check.
        n_experiments (int): total number of experiments in the design that fixed_experiments are part of.
        fixed_experiments (pd.DataFrame): fixed experiment proposals to be checked.
        partially_fixed_experiments (pd.DataFrame): partially fixed experiment proposals to be checked.
    """
    check_fixed_experiments(domain, n_experiments, fixed_experiments)
    check_partially_fixed_experiments(
        domain,
        n_experiments,
        partially_fixed_experiments,
    )
    n_fixed_experiments = len(fixed_experiments.index)

    n_partially_fixed_experiments = len(partially_fixed_experiments.index)

    if n_fixed_experiments + n_partially_fixed_experiments > n_experiments:
        warnings.warn(
            UserWarning(
                "The number of fixed experiments and partially fixed experiments exceeds the amount "
                "of the overall count of experiments. Partially fixed experiments may be cut off",
            ),
        )


def get_n_experiments(model_type: Formula, n_experiments: Optional[int] = None):
    """Determines a number of experiments which is appropriate for the model if no
    number is provided. Otherwise warns if the provided number of experiments is smaller than recommended.

    Args:
        domain (Domain): domain containing the model inputs.
        model_type (str, Formula): keyword or formulaic Formula describing the model.
        n_experiments (int, optional): number of experiments. Defaults to zero.

    Returns:
        n_experiments if an integer value for n_experiments is given. Number of model terms + 3 otherwise.

    """
    n_experiments_min = len(model_type) + 3

    if n_experiments is None:
        n_experiments = n_experiments_min
    elif n_experiments < n_experiments_min:
        warnings.warn(
            f"The minimum number of experiments is {n_experiments_min}, but the current setting is n_experiments={n_experiments}.",
        )

    return n_experiments
