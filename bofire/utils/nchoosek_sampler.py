import math
import random
from collections import Counter
from collections.abc import Iterable
from copy import deepcopy
from functools import lru_cache
from typing import NamedTuple

from bofire.data_models.constraints.api import NChooseKConstraint
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import ContinuousInput
from bofire.utils.linear_feasibility import is_linearly_feasible


# An NChooseK group: features and the allowed numbers of active ones among them.
_Group = tuple[tuple[str, ...], tuple[int, ...]]


def _get_zeroable_keys(domain: Domain) -> tuple[set[str], set[str]]:
    """Collect feature keys that can take the value zero.

    Returns:
        A tuple ``(nchoosek_keys, allow_zero_singleton_keys)`` where
        ``nchoosek_keys`` are all feature keys appearing in any
        ``NChooseKConstraint`` and ``allow_zero_singleton_keys`` are the
        keys of semi-continuous ``ContinuousInput``s (see
        ``ContinuousInput.is_semicontinuous``) that are not already part of
        an ``NChooseKConstraint``.
    """
    nchoosek_keys: set[str] = set()
    for constraint in domain.constraints.get(NChooseKConstraint):
        assert isinstance(constraint, NChooseKConstraint)
        nchoosek_keys.update(constraint.features)
    allow_zero_singleton_keys = {
        feat.key
        for feat in domain.inputs.get(ContinuousInput)
        if isinstance(feat, ContinuousInput)
        and feat.is_semicontinuous
        and feat.key not in nchoosek_keys
    }
    return nchoosek_keys, allow_zero_singleton_keys


def _nchoosek_groups(domain: Domain, allow_zero_keys: set[str]) -> list[_Group]:
    """One group per NChooseK constraint, and one per `allow_zero` input outside
    of them."""
    groups = []
    for con in domain.constraints.get(NChooseKConstraint):
        assert isinstance(con, NChooseKConstraint)
        counts = range(len(con.features) + 1)
        groups.append(
            (tuple(con.features), tuple(k for k in counts if con.count_is_valid(k)))
        )
    # Sorted, so that a seed gives the same samples in every process.
    groups += [((key,), (0, 1)) for key in sorted(allow_zero_keys)]
    return groups


def _free_counts(counts: tuple[int, ...], n_free: int, n_active: int) -> list[int]:
    """How many of a group's own features can be active when `n_active` of its
    shared features are."""
    return [k - n_active for k in counts if 0 <= k - n_active <= n_free]


def _linked_groups(groups: list[_Group]) -> list[list[int]]:
    """Indices of the groups that are connected through shared features.

    Returns:
        One list of group indices per connected set of more than one group.
    """
    components: list[tuple[set[str], list[int]]] = []  # (features, group indices)
    for i, (features, _) in enumerate(groups):
        keys, members = set(features), [i]
        for component in [c for c in components if c[0] & keys]:
            components.remove(component)
            keys |= component[0]
            members += component[1]
        components.append((keys, members))
    return [members for _, members in components if len(members) > 1]


def _ways_to_fill(
    counts: tuple[int, ...], n_free: int, n_shared: int
) -> dict[int, int]:
    """Ways to choose the active ones among a group's own features.

    Args:
        counts: The allowed numbers of active features in the group.
        n_free: Number of features that only this group contains.
        n_shared: Number of features that the group shares with other groups.

    Returns:
        For every number of active shared features, how many choices of active
        own features lead to an allowed count. Numbers without a choice are left
        out.

    For instance, with counts `(1, 2)`, three own features and one shared one:
    if the shared one is inactive, 1 or 2 of the own ones must be active (3 + 3
    choices); if it is active, 0 or 1 (1 + 3 choices), so the result is
    `{0: 6, 1: 4}`.
    """
    ways = {}
    for n_active in range(n_shared + 1):
        n_choices = sum(
            math.comb(n_free, j) for j in _free_counts(counts, n_free, n_active)
        )
        if n_choices:
            ways[n_active] = n_choices
    return ways


class _LinkedGroup(NamedTuple):
    """An NChooseK group, seen from the features it shares with its linked groups."""

    shared: frozenset[str]  # the group's features that another linked group has too
    ways_to_fill: dict[int, int]  # see `_ways_to_fill`

    def n_ways(self, n_shared_active: int) -> int:
        """Ways to finish the group once `n_shared_active` shared features are on."""
        return self.ways_to_fill.get(n_shared_active, 0)

    def has_too_many(self, n_shared_active: int) -> bool:
        """Whether so many shared features are on that no way to finish is left."""
        return n_shared_active > max(self.ways_to_fill, default=-1)


class _Overlap:
    """Draws which of the features shared by linked NChooseK groups are active.

    Groups are linked if they share features, directly or through other groups.
    Their shared features cannot be drawn group by group, because what one group
    allows depends on the others. They are drawn together instead, one after the
    other: a feature is active with a probability proportional to the number of
    valid sets that remain possible if it is. Every valid set is then equally
    likely.

    For instance, "at most 1 of {a, b}" and "at most 1 of {b, c}" share `b`. If
    `b` is inactive, 4 valid sets remain ({}, {a}, {c}, {a, c}); if it is active,
    only {b} does. So `b` is drawn active with probability 1/5.

    The number of valid sets is counted per state: how many of each group's shared
    features are active so far.
    """

    def __init__(self, groups: list[_Group], members: list[int]):
        """Prepares the counting for linked groups.

        Args:
            groups: All groups.
            members: Indices of the linked groups.

        Raises:
            ValueError: If the linked groups admit no valid set together.
        """
        occurrences = Counter(key for i in members for key in groups[i][0])
        # Sorted, so that a seed gives the same samples in every process.
        self.shared = sorted(key for key, n in occurrences.items() if n > 1)

        self._groups = []
        for i in members:
            features, counts = groups[i]
            shared = frozenset(features).intersection(self.shared)
            ways = _ways_to_fill(counts, len(features) - len(shared), len(shared))
            self._groups.append(_LinkedGroup(shared, ways))

        self._start = (0,) * len(self._groups)
        self._n_valid = lru_cache(maxsize=None)(self._count_valid_sets)
        if self._n_valid(0, self._start) == 0:
            raise ValueError(
                "The NChooseK constraints contradict each other: no set of active "
                "features satisfies all of them."
            )

    def draw(self, rng: random.Random) -> frozenset[str]:
        """Draws the active features among the shared ones."""
        active = set()
        n_active = self._start
        for n_decided, key in enumerate(self.shared):
            n_active_if_on = self._with_active(key, n_active)
            n_sets = self._n_valid(n_decided, n_active)
            n_sets_if_on = self._n_valid(n_decided + 1, n_active_if_on)
            if rng.randrange(n_sets) < n_sets_if_on:
                active.add(key)
                n_active = n_active_if_on
        return frozenset(active)

    def _with_active(self, key: str, n_active: tuple[int, ...]) -> tuple[int, ...]:
        """The number of active shared features per group once `key` is active."""
        return tuple(
            n + int(key in group.shared) for group, n in zip(self._groups, n_active)
        )

    def _count_valid_sets(self, n_decided: int, n_active: tuple[int, ...]) -> int:
        """Number of valid sets that agree with the decisions made so far.

        Args:
            n_decided: How many of the shared features are decided.
            n_active: Per group, how many of its shared features among the decided
                ones are active.
        """
        groups_and_counts = list(zip(self._groups, n_active))
        if any(group.has_too_many(n) for group, n in groups_and_counts):
            return 0
        if n_decided == len(self.shared):
            return math.prod(group.n_ways(n) for group, n in groups_and_counts)
        key = self.shared[n_decided]
        return self._n_valid(n_decided + 1, n_active) + self._n_valid(
            n_decided + 1, self._with_active(key, n_active)
        )


class ActiveSetSampler:
    """Samples sets of active features of a domain, each valid set equally likely.

    A set is valid if, for every `NChooseKConstraint`, the number of its features
    in the set lies between `min_count` and `max_count`, or is zero when
    `none_also_valid`. A `ContinuousInput` with `allow_zero=True` that is not part
    of any `NChooseKConstraint` may be in the set or not. Sets are also rejected
    when pinning all inactive zeroable features to zero leaves no point within the
    input bounds that satisfies the linear constraints. Every valid and feasible
    set is drawn with the same probability, also when constraints share features.

    The keys of all inputs that can be zero, those in an `NChooseKConstraint` and
    the `allow_zero` inputs, are available as `zeroable_keys`.
    """

    def __init__(self, domain: Domain):
        """Prepares the sampling for a domain.

        Args:
            domain: Domain to sample from. It must not change afterwards.

        Raises:
            ValueError: If the NChooseK constraints contradict each other.
        """
        self.domain = domain
        nchoosek_keys, allow_zero_keys = _get_zeroable_keys(domain)
        self.zeroable_keys = nchoosek_keys | allow_zero_keys

        self._groups = _nchoosek_groups(domain, allow_zero_keys)
        self._overlaps = [
            _Overlap(self._groups, members) for members in _linked_groups(self._groups)
        ]
        self._shared: set[str] = set().union(*(o.shared for o in self._overlaps))
        # Each distinct set costs at most one feasibility solve.
        self._feasible: dict[frozenset[str], bool] = {}

    def sample(
        self,
        n: int = 1,
        seed: int | None = None,
        max_iters: int = 1000,
        distinct: bool = False,
    ) -> list[tuple[str, ...]]:
        """Samples sets of active feature keys.

        Args:
            n: Number of sets to draw.
            seed: Random seed. Defaults to `None` (non-deterministic).
            max_iters: Maximum number of attempts per set to find one that
                satisfies the linear constraints.
            distinct: Whether to avoid repeating a set before all have been
                drawn. Each set is then drawn uniformly from those not drawn yet;
                once `max_iters` attempts find no new one, all sets are available
                again, and every later round has the size of the first.

        Returns:
            `n` sorted tuples of active feature keys.

        Raises:
            ValueError: If no set satisfying the linear constraints is found
                within `max_iters` attempts.
        """
        rng = random.Random(seed)
        if distinct:
            return self._draw_in_rounds(rng, n, max_iters)
        return [self._draw_feasible(rng, max_iters) for _ in range(n)]

    def _draw_in_rounds(
        self, rng: random.Random, n: int, max_iters: int
    ) -> list[tuple[str, ...]]:
        """Draws `n` feasible sets in rounds, without repeating a set within a
        round."""
        sets: list[tuple[str, ...]] = []
        drawn: set[tuple[str, ...]] = set()
        round_size = None  # number of distinct sets, known after the first round
        for _ in range(n):
            if len(drawn) == round_size:
                drawn.clear()
            active = self._find_feasible(rng, max_iters, avoid=drawn)
            if active is None:  # every set has been drawn
                round_size = len(drawn)
                drawn.clear()
                active = self._draw_feasible(rng, max_iters)
            drawn.add(active)
            sets.append(active)
        return sets

    def _draw_feasible(self, rng: random.Random, max_iters: int) -> tuple[str, ...]:
        """Draws a feasible set.

        Raises:
            ValueError: If none is found within `max_iters` attempts.
        """
        active = self._find_feasible(rng, max_iters, avoid=set())
        if active is None:
            raise ValueError(
                f"Failed to sample a valid NChooseK combination after "
                f"{max_iters} attempts. Check that the NChooseK constraints "
                f"are compatible with the input bounds and the linear "
                f"constraints (e.g. a mixture sum=1 forbids the empty subset).",
            )
        return active

    def _find_feasible(
        self, rng: random.Random, max_iters: int, avoid: set[tuple[str, ...]]
    ) -> tuple[str, ...] | None:
        """The first feasible set not in `avoid` among `max_iters` draws, sorted,
        or `None` if there is none."""
        for _ in range(max_iters):
            active = self._draw_active_set(rng)
            if self._is_feasible(active):
                key = tuple(sorted(active))
                if key not in avoid:
                    return key
        return None

    def pinned_domain(self, active: Iterable[str]) -> Domain:
        """The domain restricted to one set of active features.

        The inactive zeroable inputs are pinned to zero, the active ones keep their
        bounds and can no longer be zero, and the NChooseK constraints are dropped.
        Every point of the returned domain therefore satisfies them.

        Args:
            active: Keys of the active features, e.g. one set from `sample`.

        Returns:
            A copy of the domain; the domain of the sampler is not modified.
        """
        active = set(active)
        domain = deepcopy(self.domain)
        domain.constraints = domain.constraints.get(excludes=NChooseKConstraint)
        for key in self.zeroable_keys:
            feature = domain.inputs.get_by_key(key)
            assert isinstance(feature, ContinuousInput)
            feature.allow_zero = False
            if key not in active:
                feature.bounds = [0.0, 0.0]
        return domain

    def bounds(self, active: Iterable[str]) -> list[tuple[float, float]]:
        """Bounds of the continuous inputs, in domain order, for one set of active
        features: `(0, 0)` for inactive zeroable inputs, the input's bounds else.

        Args:
            active: Keys of the active features, e.g. one set from `sample`.
        """
        active = set(active)
        return [
            (0.0, 0.0)
            if feature.key in self.zeroable_keys and feature.key not in active
            else (float(feature.bounds[0]), float(feature.bounds[1]))
            for feature in self.domain.inputs.get(ContinuousInput)
        ]

    def _draw_active_set(self, rng: random.Random) -> set[str]:
        """Draws a set of active features uniformly from all valid sets.

        The active features among those shared by groups are drawn first; then
        every group draws how many and which of its own features are active.
        """
        active: set[str] = set()
        for overlap in self._overlaps:
            active |= overlap.draw(rng)

        for features, counts in self._groups:
            own = [key for key in features if key not in self._shared]
            # Own features are in no other group, so only shared ones are active.
            n_active = len(active.intersection(features))
            options = _free_counts(counts, len(own), n_active)
            weights = [math.comb(len(own), k) for k in options]
            n = rng.choices(options, weights=weights)[0]
            active.update(rng.sample(own, n))
        return active

    def _is_feasible(self, active: set[str]) -> bool:
        """Whether the linear constraints can hold if all other zeroable features
        are zero."""
        inactive = frozenset(self.zeroable_keys - active)
        if inactive not in self._feasible:
            self._feasible[inactive] = is_linearly_feasible(self.domain, inactive)
        return self._feasible[inactive]
