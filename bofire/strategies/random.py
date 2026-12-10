import itertools
import math
import random
import warnings
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, cast

import numpy as np
import pandas as pd
import torch
from botorch.exceptions.errors import InfeasibilityError
from botorch.optim.initializers import sample_q_batches_from_polytope
from botorch.optim.parameter_constraints import _generate_unfixed_lin_constraints
from pydantic.types import PositiveInt
from typing_extensions import Self

import bofire.data_models.strategies.api as data_models
from bofire.data_models.constraints.api import (
    AnyContinuousConstraint,
    InterpointEqualityConstraint,
    LinearEqualityConstraint,
    LinearInequalityConstraint,
    NChooseKConstraint,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import (
    CategoricalInput,
    ContinuousInput,
    DiscreteInput,
)
from bofire.data_models.samplers.api import AnySampler, UniformSampler
from bofire.strategies.progress import AskProgressCallback
from bofire.strategies.strategy import Strategy, make_strategy
from bofire.utils.linear_feasibility import is_linearly_feasible
from bofire.utils.torch_tools import (
    get_interpoint_constraints,
    get_linear_constraints,
    tkwargs,
)


@dataclass(frozen=True)
class _NChooseKGroup:
    """Features of which the number of active ones must lie in ``counts``.

    One group per ``NChooseKConstraint`` and one per ``allow_zero`` input that is
    not part of any of them. ``counts`` is ordered as the draws expect it.
    """

    features: Tuple[str, ...]
    counts: Tuple[int, ...]


@dataclass(frozen=True)
class _OverlappingGroups:
    """Groups linked by shared features, with every on/off assignment of the
    shared features that leaves at least one allowed set, weighted by the number
    of allowed sets agreeing with it."""

    shared: Tuple[str, ...]
    assignments: Tuple[Tuple[bool, ...], ...]
    weights: Tuple[int, ...]


def _nchoosek_groups(domain: Domain) -> List[_NChooseKGroup]:
    groups = []
    for con in domain.constraints.get(NChooseKConstraint):
        assert isinstance(con, NChooseKConstraint)
        counts = list(range(con.min_count, con.max_count + 1))
        if con.none_also_valid and 0 not in counts:
            counts.insert(0, 0)
        groups.append(_NChooseKGroup(tuple(con.features), tuple(counts)))
    _, allow_zero_keys = RandomStrategy._get_zeroable_keys(domain)
    # sorted, so that draws do not depend on the iteration order of a set
    for key in sorted(allow_zero_keys):
        groups.append(_NChooseKGroup((key,), (0, 1)))
    return groups


def _free_counts(group: _NChooseKGroup, n_free: int, n_active: int) -> List[int]:
    """Numbers of a group's own features that can be active, given ``n_active``
    of its shared features are active."""
    return [k - n_active for k in group.counts if 0 <= k - n_active <= n_free]


def _overlapping_groups(
    groups: List[_NChooseKGroup],
) -> Dict[int, _OverlappingGroups]:
    """Finds the groups sharing features, keyed by the index of each group.

    Raises:
        ValueError: If overlapping groups leave no allowed set.
    """
    parent = list(range(len(groups)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: Dict[str, int] = {}
    for i, group in enumerate(groups):
        for key in group.features:
            if key in owner:
                parent[root(i)] = root(owner[key])
            else:
                owner[key] = i
    components: Dict[int, List[int]] = {}
    for i in range(len(groups)):
        components.setdefault(root(i), []).append(i)

    overlapping: Dict[int, _OverlappingGroups] = {}
    for members in components.values():
        if len(members) == 1:
            continue
        seen: Counter = Counter(key for i in members for key in groups[i].features)
        shared = tuple(key for key in seen if seen[key] > 1)
        assignments, weights = [], []
        for assignment in itertools.product((False, True), repeat=len(shared)):
            active = {key for key, on in zip(shared, assignment) if on}
            weight = 1
            for i in members:
                features = groups[i].features
                n_free = sum(key not in shared for key in features)
                n_active = sum(key in active for key in features)
                weight *= sum(
                    math.comb(n_free, j)
                    for j in _free_counts(groups[i], n_free, n_active)
                )
            if weight > 0:
                assignments.append(assignment)
                weights.append(weight)
        if not assignments:
            raise ValueError(
                "The NChooseK constraints contradict each other: no set of active "
                "features satisfies all of them."
            )
        component = _OverlappingGroups(shared, tuple(assignments), tuple(weights))
        for i in members:
            overlapping[i] = component
    return overlapping


def _draw_active_features(
    groups: List[_NChooseKGroup],
    overlapping: Dict[int, _OverlappingGroups],
    rng: random.Random,
) -> set[str]:
    """Draws a set of active features uniformly from all sets that satisfy every
    group."""
    active: set[str] = set()
    drawn: Dict[int, set[str]] = {}
    for i, group in enumerate(groups):
        component = overlapping.get(i)
        if component is None:
            k = rng.choices(
                group.counts,
                weights=[math.comb(len(group.features), k) for k in group.counts],
                k=1,
            )[0]
            active.update(rng.sample(group.features, k))
            continue
        if id(component) not in drawn:
            assignment = rng.choices(
                component.assignments, weights=component.weights, k=1
            )[0]
            drawn[id(component)] = {
                key for key, on in zip(component.shared, assignment) if on
            }
            active.update(drawn[id(component)])
        shared_active = drawn[id(component)]
        free = [key for key in group.features if key not in component.shared]
        n_active = sum(key in shared_active for key in group.features)
        js = _free_counts(group, len(free), n_active)
        j = rng.choices(js, weights=[math.comb(len(free), j) for j in js], k=1)[0]
        active.update(rng.sample(free, j))
    return active


class RandomStrategy(Strategy):
    """Functional random strategy: draws random candidates that satisfy the
    constraints of the domain.

    How the candidates are drawn depends on the constraints:

    1. Without constraints, every input is sampled by `fallback_sampler`.
    2. With linear or interpoint constraints, the continuous inputs are drawn by a
       random walk inside the feasible region (hit-and-run); categorical and
       discrete inputs are still sampled by `fallback_sampler`.
    3. With NChooseK constraints or semi-continuous inputs (`allow_zero`), the
       strategy first draws up to `max_combinations` sets of active inputs, sets the
       other ones to zero and samples each set as in 2.
    4. Nonlinear and product constraints can't be built into the sampling;
       candidates drawn as above are kept only if they satisfy them (rejection
       sampling).

    Args:
        data_model: The data model for the random strategy.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        data_model: data_models.RandomStrategy,
        **kwargs,
    ):
        super().__init__(data_model=data_model, **kwargs)
        self.num_base_samples = data_model.num_base_samples
        self.max_iters = data_model.max_iters
        self.fallback_sampler = data_model.fallback_sampler
        self.n_burnin = data_model.n_burnin
        self.n_thinning = data_model.n_thinning
        self.max_combinations = data_model.max_combinations
        self.nchoosek_max_iters = data_model.nchoosek_max_iters

    def has_sufficient_experiments(self) -> bool:
        """Check if there are sufficient experiments for the strategy.

        Returns:
            bool: True if there are sufficient experiments, False otherwise.

        """
        return True

    def _ask(
        self,
        candidate_count: PositiveInt,
        progress_callback: Optional[AskProgressCallback] = None,
    ) -> pd.DataFrame:
        """Generate candidate samples using the random strategy.

        If the domain is compatible with polytope sampling, it uses the polytope sampling to generate
        candidate samples. Otherwise, it performs rejection sampling by repeatedly generating candidate
        samples until the desired number of valid samples is obtained.

        Args:
            candidate_count (PositiveInt): The number of candidate samples to generate.

        Returns:
            pd.DataFrame: A DataFrame containing the generated candidate samples.

        """
        # no nonlinear constraints present --> no rejection sampling needed
        if len(self.domain.constraints) == len(
            self.domain.constraints.get(
                [
                    LinearInequalityConstraint,
                    LinearEqualityConstraint,
                    NChooseKConstraint,
                    InterpointEqualityConstraint,
                ],
            ),
        ):
            return self._sample_with_nchooseks(candidate_count)
        # perform the rejection sampling
        num_base_samples = self.num_base_samples or candidate_count
        n_iters = 0
        n_found = 0
        valid_samples = []
        while n_found < candidate_count:
            if n_iters > self.max_iters:
                raise ValueError("Maximum iterations exceeded in rejection sampling.")
            samples = self._sample_with_nchooseks(num_base_samples)
            valid = self.domain.constraints.is_fulfilled(samples)
            n_found += np.sum(valid)
            valid_samples.append(samples[valid])
            n_iters += 1
        return pd.concat(valid_samples, ignore_index=True).iloc[:candidate_count]

    @staticmethod
    def _get_zeroable_keys(domain: Domain) -> Tuple[set[str], set[str]]:
        """Collect feature keys that can take the value zero.

        Returns:
            A tuple ``(nchoosek_keys, allow_zero_singleton_keys)`` where
            ``nchoosek_keys`` are all feature keys appearing in any
            ``NChooseKConstraint`` and ``allow_zero_singleton_keys`` are the
            keys of ``ContinuousInput``s with ``allow_zero=True`` that are
            not already part of an ``NChooseKConstraint``.
        """
        nchoosek_keys: set[str] = set()
        for constraint in domain.constraints.get(NChooseKConstraint):
            assert isinstance(constraint, NChooseKConstraint)
            nchoosek_keys.update(constraint.features)
        allow_zero_singleton_keys = {
            feat.key
            for feat in domain.inputs.get(ContinuousInput)
            if isinstance(feat, ContinuousInput)
            and feat.allow_zero
            and feat.key not in nchoosek_keys
        }
        return nchoosek_keys, allow_zero_singleton_keys

    def _sample_with_nchooseks(
        self,
        candidate_count: int,
    ) -> pd.DataFrame:
        """Sample from the domain with NChooseK constraints.

        Args:
            candidate_count (int): The number of samples to generate.

        Returns:
            pd.DataFrame: A DataFrame containing the sampled data.

        """
        nchoosek_keys, allow_zero_keys = self._get_zeroable_keys(self.domain)
        zeroable_keys = nchoosek_keys | allow_zero_keys

        if zeroable_keys:
            # Draw a uniform sample of valid active-feature subsets (one per
            # NChooseK constraint plus one per allow_zero singleton). We draw
            # at most `max_combinations` distinct subsets; their multiplicities
            # in `drawn` determine how many polytope samples each subset gets.
            n_combos = min(self.max_combinations, candidate_count)
            drawn = self.sample_valid_nchoosek_features(
                domain=self.domain,
                seed=self._get_seed(),
                n=n_combos,
                max_iters=self.nchoosek_max_iters,
            )
            combinations = Counter(drawn)

            # Each sampled subset gets `count * sampling_multiplier` polytope
            # samples, so the total before final resampling is at least
            # `candidate_count`.
            sampling_multiplier = math.ceil(candidate_count / n_combos)

            samples = []
            for combo, count in combinations.items():
                # Clone the domain and turn the NChooseK problem into a plain
                # polytope problem: drop the NChooseK constraints, then pin
                # every zeroable feature that wasn't selected to bounds [0, 0].
                domain = deepcopy(self.domain)
                domain.constraints = domain.constraints.get(excludes=NChooseKConstraint)
                for key in zeroable_keys - set(combo):
                    feat = domain.inputs.get_by_key(key=key)
                    assert isinstance(feat, ContinuousInput)
                    feat.bounds = [0.0, 0.0]
                samples.append(
                    self._sample_from_polytope(
                        domain=domain,
                        fallback_sampler=self.fallback_sampler,
                        n_burnin=self.n_burnin,
                        n_thinning=self.n_thinning,
                        seed=self._get_seed(),
                        n=count * sampling_multiplier,
                    ),
                )
            samples = pd.concat(samples, axis=0, ignore_index=True)
            return samples.sample(
                n=candidate_count,
                replace=False,
                ignore_index=True,
                random_state=self._get_seed(),
            )

        return self._sample_from_polytope(
            domain=self.domain,
            fallback_sampler=self.fallback_sampler,
            n_burnin=self.n_burnin,
            n_thinning=self.n_thinning,
            seed=self._get_seed(),
            n=candidate_count,
        )

    @staticmethod
    def sample_valid_nchoosek_features(
        domain: Domain,
        seed: Optional[int] = None,
        n: int = 1,
        max_iters: int = 1000,
    ) -> List[Tuple[str, ...]]:
        """Sample sets of active feature keys uniformly from all valid subsets.

        A subset is valid if, for every ``NChooseKConstraint``, the number of its
        features in the subset lies between ``min_count`` and ``max_count``, or is
        zero when ``none_also_valid``. A ``ContinuousInput`` with
        ``allow_zero=True`` that is not part of any ``NChooseKConstraint`` may be
        in the subset or not. Subsets are also rejected when pinning all inactive
        zeroable features to zero leaves no point within the input bounds that
        satisfies the linear constraints. Every valid and feasible subset is drawn
        with the same probability, also when constraints share features.

        Args:
            domain: Domain to sample from.
            seed: Random seed used to initialise the internal sampler.
                Defaults to ``None`` (non-deterministic).
            n: Number of combinations to draw. Defaults to 1.
            max_iters: Maximum number of attempts per combination to find one
                that satisfies the linear constraints. Defaults to 1000.

        Returns:
            A list of ``n`` sorted tuples of active feature keys.

        Raises:
            ValueError: If the NChooseK constraints contradict each other, or if
                no combination satisfying the linear constraints is found within
                ``max_iters`` attempts.
        """
        rng = random.Random(seed)
        groups = _nchoosek_groups(domain)
        overlapping = _overlapping_groups(groups)
        nchoosek_keys, allow_zero_keys = RandomStrategy._get_zeroable_keys(domain)
        zeroable_keys = nchoosek_keys | allow_zero_keys
        # Each distinct subset costs at most one feasibility solve.
        feasible: Dict[frozenset, bool] = {}

        results: List[Tuple[str, ...]] = []
        for _ in range(n):
            for _ in range(max_iters):
                active = _draw_active_features(groups, overlapping, rng)
                inactive = frozenset(zeroable_keys - active)
                if inactive not in feasible:
                    feasible[inactive] = is_linearly_feasible(domain, inactive)
                if not feasible[inactive]:
                    continue
                results.append(tuple(sorted(active)))
                break
            else:
                raise ValueError(
                    f"Failed to sample a valid NChooseK combination after "
                    f"{max_iters} attempts. Check that the NChooseK constraints "
                    f"are compatible with the input bounds and the linear "
                    f"constraints (e.g. a mixture sum=1 forbids the empty subset).",
                )
        return results

    @staticmethod
    def _sample_from_polytope(
        domain: Domain,
        n: int,
        fallback_sampler: AnySampler = UniformSampler(),  # noqa: B008 (frozen)
        n_burnin: int = 1000,
        n_thinning: int = 32,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """Sample points from a polytope defined by the given domain.

        Args:
            n (int): The number of points to sample.
            domain (Domain): The domain defining the polytope.
            fallback_sampler: The sampler for inputs without constraints.
            n_burnin (int, optional): The number of burn-in samples for the polytope sampler. Defaults to 1000.
            n_thinning (int, optional): The thinning factor for the polytope sampler. Defaults to 32.
            seed (Optional[int], optional): The seed value for random number generation. Defaults to None.

        Returns:
            pd.DataFrame: A DataFrame containing the sampled points.

        """
        if seed is None:
            seed = int(np.random.default_rng().integers(1, 1000000))

        # here we have to adapt for categoricals
        if len(domain.constraints.get(AnyContinuousConstraint)) == 0:
            return domain.inputs.sample(n, fallback_sampler, seed=seed)

        # check if we have pseudo fixed features in the linear equality constraints
        # a pseudo fixed is a linear euquality constraint with only one feature included
        # this can happen when fixing features when sampling with NChooseK constraints
        eqs = get_linear_constraints(
            domain=domain,
            constraint=LinearEqualityConstraint,
            unit_scaled=False,
        )
        cleaned_eqs = []
        fixed_features: Dict[str, float] = {  # ty: ignore[invalid-assignment]
            feat.key: feat.fixed_value()[0]  # ty: ignore[not-subscriptable]
            for feat in domain.inputs.get(ContinuousInput)
            if feat.is_fixed()
        }

        for eq in eqs:
            if (
                len(eq[0]) == 1
            ):  # only one coefficient, so this is a pseudo fixed feature
                key = domain.inputs.get_keys(ContinuousInput)[eq[0][0]]
                value = float(eq[2] / eq[1][0])
                feat = domain.inputs.get_by_key(key)
                assert isinstance(feat, ContinuousInput)
                if not feat.lower_bound - 1e-9 <= value <= feat.upper_bound + 1e-9:
                    raise InfeasibilityError(
                        f"Linear equality fixes `{key}` to {value}, which is outside "
                        f"its bounds {list(feat.bounds)}."
                    )
                fixed_features[key] = value
            else:
                cleaned_eqs.append(eq)

        fixed_features_indices: Dict[int, float] = {
            domain.inputs.get_keys(ContinuousInput).index(key): value
            for key, value in fixed_features.items()
        }

        ineqs = get_linear_constraints(
            domain=domain,
            constraint=LinearInequalityConstraint,
            unit_scaled=False,
        )

        interpoints = get_interpoint_constraints(domain=domain, n_candidates=n)

        lower = [
            feat.lower_bound
            for feat in domain.inputs.get(ContinuousInput)
            if feat.key not in fixed_features
        ]

        upper = [
            feat.upper_bound
            for feat in domain.inputs.get(ContinuousInput)
            if feat.key not in fixed_features
        ]

        if len(lower) == 0:
            warnings.warn(
                "Nothing to sample, all is fixed. Just the fixed set is returned.",
                UserWarning,
            )
            samples = pd.DataFrame(
                data=np.nan,
                index=range(n),
                columns=domain.inputs.get_keys(ContinuousInput),
            )
        else:
            bounds = torch.tensor([lower, upper]).to(**tkwargs)

            unfixed_ineqs = _generate_unfixed_lin_constraints(
                constraints=ineqs,
                eq=False,
                fixed_features=fixed_features_indices,
                dimension=len(domain.inputs.get(ContinuousInput)),
            )
            unfixed_eqs = _generate_unfixed_lin_constraints(
                constraints=cleaned_eqs,
                eq=True,
                fixed_features=fixed_features_indices,
                dimension=len(domain.inputs.get(ContinuousInput)),
            )
            unfixed_interpoints = _generate_unfixed_lin_constraints(
                constraints=interpoints,
                eq=True,
                fixed_features=fixed_features_indices,
                dimension=len(domain.inputs.get(ContinuousInput)),
            )

            combined_eqs = unfixed_eqs + unfixed_interpoints

            # now use the hit and run sampler
            candidates = sample_q_batches_from_polytope(
                n=1,
                q=n,
                bounds=bounds.to(**tkwargs),
                inequality_constraints=(
                    unfixed_ineqs if len(unfixed_ineqs) > 0 else None
                ),
                equality_constraints=combined_eqs if len(combined_eqs) > 0 else None,
                n_burnin=n_burnin,
                n_thinning=n_thinning,
                seed=seed,
            ).squeeze(dim=0)

            # check that the random generated candidates are not always the same
            if (candidates.unique(dim=0).shape[0] != n) and (n > 1):
                warnings.warn("Generated candidates are not unique!")

            free_continuals = [
                feat.key
                for feat in domain.inputs.get(ContinuousInput)
                if feat.key not in fixed_features
            ]
            # setup the output
            samples = pd.DataFrame(
                data=candidates.detach().numpy(),
                index=range(n),
                columns=free_continuals,
            )

        # setup the categoricals and discrete ones as uniform sampled vals
        # we have to make sure here that no fixed ones occur here
        samples = pd.concat(
            [
                samples,
                domain.inputs.get([CategoricalInput, DiscreteInput])
                .get_free()
                .sample(
                    n,
                    sampler=fallback_sampler,
                    seed=seed,
                ),
            ],
            axis=1,
            ignore_index=False,
        )

        # setup the fixed continuous ones
        for key, value in fixed_features.items():
            samples[key] = value
        # setup the fixed discrete/categorical ones
        for feat in domain.inputs.get([CategoricalInput, DiscreteInput]).get_fixed():
            samples[feat.key] = feat.fixed_value()[0]

        return samples[domain.inputs.get_keys()]

    @classmethod
    def make(
        cls,
        domain: Domain,
        fallback_sampler: AnySampler | None = None,
        n_burnin: int | None = None,
        n_thinning: int | None = None,
        num_base_samples: int | None = None,
        max_iters: int | None = None,
        max_combinations: int | None = None,
        nchoosek_max_iters: int | None = None,
        seed: int | None = None,
    ) -> Self:
        """Create a new instance of the RandomStrategy class.
        Args:
            domain: The domain we randomly sample from.
            fallback_sampler: The sampler for inputs without constraints.
            n_burnin: The number of burn-in samples for the polytope sampler.
            n_thinning: The thinning factor for the polytope sampler.
            num_base_samples: The number of base samples for rejection sampling.
            max_iters: The maximum number of iterations for rejection sampling.
            max_combinations: The maximum number of distinct NChooseK feature combinations to draw per ask.
            nchoosek_max_iters: The maximum number of rejection-sampling attempts per drawn NChooseK combination.
            seed: The seed value for random number generation.
        Returns:
            RandomStrategy: A new instance of the RandomStrategy class.
        """
        return cast(Self, make_strategy(cls, data_models.RandomStrategy, locals()))
