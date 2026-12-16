import itertools
import random
from collections import Counter

import pytest

from bofire.data_models.constraints.api import (
    LinearEqualityConstraint,
    NChooseKConstraint,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import ContinuousInput
from bofire.utils.nchoosek_sampler import ActiveSetSampler, _Overlap, _ways_to_fill


def test_sample_valid_nchoosek_features_uniform_over_subsets():
    """With one NChooseK on n=5 features and k in [1, 3], there are
    C(5,1)+C(5,2)+C(5,3) = 25 valid subsets. With uniform sampling each
    should appear with frequency ~1/25.
    """
    inputs = [ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(5)]
    constraint = NChooseKConstraint(
        features=[f"x{i}" for i in range(5)],
        min_count=1,
        max_count=3,
        none_also_valid=False,
    )
    domain = Domain.from_lists(inputs=inputs, constraints=[constraint])
    n_samples = 25_000
    samples = ActiveSetSampler(domain).sample(seed=0, n=n_samples)
    counts: dict = {}
    for s in samples:
        counts[s] = counts.get(s, 0) + 1
    assert len(counts) == 25, f"Expected 25 unique subsets, got {len(counts)}"
    expected = n_samples / 25
    for subset, count in counts.items():
        rel = abs(count - expected) / expected
        assert (
            rel < 0.20
        ), f"Subset {subset} count {count} too far from expected {expected:.0f}"


def test_sample_valid_nchoosek_features_none_also_valid():
    """When none_also_valid=True, the empty subset is in the support."""
    inputs = [ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(3)]
    constraint = NChooseKConstraint(
        features=["x0", "x1", "x2"],
        min_count=2,
        max_count=3,
        none_also_valid=True,
    )
    domain = Domain.from_lists(inputs=inputs, constraints=[constraint])
    samples = ActiveSetSampler(domain).sample(seed=1, n=2000)
    unique = set(samples)
    # Valid subsets: () + C(3,2) + C(3,3) = 1 + 3 + 1 = 5
    assert len(unique) == 5
    assert () in unique


def test_sample_valid_nchoosek_features_allow_zero_singletons():
    """Without any NChooseK, allow_zero=True features form singleton groups."""
    inputs = [
        ContinuousInput(key="a", bounds=(0.1, 1), allow_zero=True),
        ContinuousInput(key="b", bounds=(0.1, 1), allow_zero=True),
        ContinuousInput(key="c", bounds=(0.1, 1)),
    ]
    domain = Domain.from_lists(inputs=inputs)
    samples = ActiveSetSampler(domain).sample(seed=2, n=2000)
    unique = set(samples)
    # Each of {a, b} can be on or off independently -> 4 subsets
    assert unique == {(), ("a",), ("b",), ("a", "b")}


def test_sample_valid_nchoosek_features_empty_returns_empty_tuple():
    """Domain without NChooseK and without allow_zero features yields ()."""
    inputs = [ContinuousInput(key="x", bounds=(0, 1))]
    domain = Domain.from_lists(inputs=inputs)
    samples = ActiveSetSampler(domain).sample(seed=3, n=4)
    assert samples == [(), (), (), ()]


def test_sample_valid_nchoosek_features_only_feasible_subsets():
    """Subsets that cannot satisfy the mixture constraint are never drawn."""
    inputs = [
        ContinuousInput(key="a", bounds=(0, 0.3)),
        ContinuousInput(key="b", bounds=(0, 0.3)),
        ContinuousInput(key="c", bounds=(0, 1)),
    ]
    domain = Domain.from_lists(
        inputs=inputs,
        constraints=[
            LinearEqualityConstraint(
                features=["a", "b", "c"], coefficients=[1, 1, 1], rhs=1.0
            ),
            NChooseKConstraint(
                features=["a", "b", "c"],
                min_count=1,
                max_count=2,
                none_also_valid=False,
            ),
        ],
    )
    samples = ActiveSetSampler(domain).sample(seed=1, n=500)
    # {a}, {b} and {a, b} cannot reach a sum of 1
    assert set(samples) == {("c",), ("a", "c"), ("b", "c")}


def test_sample_valid_nchoosek_features_no_feasible_subset():
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b"]],
        constraints=[
            LinearEqualityConstraint(features=["a", "b"], coefficients=[1, 1], rhs=1.0),
            NChooseKConstraint(
                features=["a", "b"], min_count=0, max_count=0, none_also_valid=True
            ),
        ],
    )
    with pytest.raises(ValueError, match="Failed to sample a valid NChooseK"):
        ActiveSetSampler(domain).sample(seed=1, n=1, max_iters=20)


def test_sample_valid_nchoosek_features_uniform_with_overlap():
    """`b` is shared: drawing it via either constraint must not make `{b}` more
    likely than the other four allowed sets."""
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in "abc"],
        constraints=[
            NChooseKConstraint(
                features=["a", "b"], min_count=0, max_count=1, none_also_valid=True
            ),
            NChooseKConstraint(
                features=["b", "c"], min_count=0, max_count=1, none_also_valid=True
            ),
        ],
    )
    samples = ActiveSetSampler(domain).sample(seed=0, n=5_000)
    counts = Counter(samples)
    assert set(counts) == {(), ("a",), ("b",), ("c",), ("a", "c")}
    assert all(abs(n - 1_000) < 150 for n in counts.values())


def test_sample_valid_nchoosek_features_tight_overlapping_constraints():
    """Four "exactly 2 of 6" constraints, each overlapping the next by four
    features: few combinations of independent per-constraint draws satisfy all
    of them, yet valid sets exist. Every valid set must be drawn equally often."""
    keys = [f"x{i}" for i in range(12)]
    constraints = [
        NChooseKConstraint(
            features=keys[i : i + 6], min_count=2, max_count=2, none_also_valid=False
        )
        for i in (0, 2, 4, 6)
    ]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in keys],
        constraints=constraints,
    )
    valid = {
        tuple(sorted(k for k, on in zip(keys, flags) if on))
        for flags in itertools.product((False, True), repeat=len(keys))
        if all(
            c.count_is_valid(sum(on for k, on in zip(keys, flags) if k in c.features))
            for c in constraints
        )
    }
    n = 20_000
    counts = Counter(ActiveSetSampler(domain).sample(seed=0, n=n))
    assert set(counts) == valid
    expected = n / len(valid)
    tolerance = 5 * (expected * (1 - 1 / len(valid))) ** 0.5
    assert all(abs(c - expected) < tolerance for c in counts.values())


def test_sample_valid_nchoosek_features_contradictory_constraints():
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in "ab"],
        constraints=[
            NChooseKConstraint(
                features=["a", "b"], min_count=1, max_count=1, none_also_valid=False
            ),
            NChooseKConstraint(
                features=["a", "b"], min_count=2, max_count=2, none_also_valid=False
            ),
        ],
    )
    with pytest.raises(ValueError, match="contradict"):
        ActiveSetSampler(domain)


def test_ways_to_fill():
    # Shared feature inactive: 1 or 2 of the 3 own features (3 + 3 choices).
    # Shared feature active: 0 or 1 of them (1 + 3 choices).
    assert _ways_to_fill((1, 2), n_free=3, n_shared=1) == {0: 6, 1: 4}


def test_overlap_draws_shared_feature_by_number_of_valid_sets():
    """ "At most 1 of {a, b}" and "at most 1 of {b, c}" have 5 valid sets, one of
    them with `b` active."""
    groups = [(("a", "b"), (0, 1)), (("b", "c"), (0, 1))]
    overlap = _Overlap(groups, members=[0, 1])
    assert overlap.shared == ["b"]
    rng = random.Random(0)
    n = 20_000
    n_active = sum("b" in overlap.draw(rng) for _ in range(n))
    assert n_active / n == pytest.approx(0.2, abs=0.02)
