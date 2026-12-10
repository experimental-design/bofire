import itertools
import warnings
from collections import Counter

import numpy as np
import pytest
from botorch.exceptions.errors import InfeasibilityError
from pandas.testing import assert_frame_equal

import bofire.data_models.strategies.api as data_models
import bofire.strategies.api as strategies
from bofire.data_models.constraints.api import (
    CategoricalExcludeConstraint,
    InterpointEqualityConstraint,
    LinearEqualityConstraint,
    LinearInequalityConstraint,
    NChooseKConstraint,
    NonlinearEqualityConstraint,
    NonlinearInequalityConstraint,
    SelectionCondition,
    ThresholdCondition,
)
from bofire.data_models.domain.api import Domain, Inputs, Outputs
from bofire.data_models.features.api import (
    CategoricalInput,
    ContinuousInput,
    ContinuousOutput,
    DiscreteInput,
)
from bofire.data_models.features.descriptors import Descriptors
from bofire.data_models.samplers.api import (
    LatinHypercubeSampler,
    SobolSampler,
    UniformSampler,
)


warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, append=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

if0 = ContinuousInput(key="if0", bounds=(0, 1))
if1 = ContinuousInput(key="if1", bounds=(0, 2))
if2 = ContinuousInput(key="if2", bounds=(0, 3))
if3 = CategoricalInput(key="if3", categories=["c1", "c2", "c3"])
if4 = CategoricalInput(
    key="if4",
    categories=["A", "B", "C"],
    allowed=[True, True, False],
)
if5 = CategoricalInput(key="if5", categories=["A", "B"], allowed=[True, False])
if6 = CategoricalInput(
    key="if6",
    categories=["A", "B", "C"],
    descriptors=Descriptors(columns={"d1": [1, 3, 5], "d2": [2, 7, 1]}),
)
if7 = DiscreteInput(key="if7", values=[0, 1, 5])

of1 = ContinuousOutput(key="of1")

c1 = LinearEqualityConstraint(features=["if0", "if1"], coefficients=[1, 1], rhs=1)
c2 = LinearInequalityConstraint(features=["if0", "if1"], coefficients=[1, 1], rhs=1)
c3 = NonlinearEqualityConstraint(
    expression="if0**2 + if1**2 - 1", features=["if0", "if1"]
)
c4 = NonlinearInequalityConstraint(
    expression="if0**2 + if1**2 - 1", features=["if0", "if1"]
)
c5 = NChooseKConstraint(
    features=["if0", "if1", "if2"],
    min_count=0,
    max_count=2,
    none_also_valid=False,
)
c6 = CategoricalExcludeConstraint(
    features=["if4", "if2"],
    conditions=[
        SelectionCondition(selection=["A"]),
        ThresholdCondition(threshold=0.5, operator=">"),
    ],
    logical_op="AND",
)

supported_domains = [
    Domain.from_lists(
        # continuous features
        inputs=[if0, if1],
        outputs=[of1],
        constraints=[],
    ),
    Domain.from_lists(
        # continuous features incl. with fixed values
        inputs=[if0, if1, if2],
        outputs=[of1],
        constraints=[],
    ),
    Domain.from_lists(
        # all feature types
        inputs=[if1, if3, if6, if7],
        outputs=[of1],
        constraints=[],
    ),
    Domain.from_lists(
        # all feature types incl. with fixed values
        inputs=[if1, if2, if3, if4, if5, if6, if7],
        outputs=[of1],
        constraints=[],
    ),
    Domain.from_lists(
        # all feature types, linear equality
        inputs=[if0, if1, if2, if3, if4, if5, if6, if7],
        outputs=[of1],
        constraints=[c1],
    ),
    Domain.from_lists(
        # all feature types, linear inequality
        inputs=[if0, if1, if2, if3, if4, if5, if6, if7],
        outputs=[of1],
        constraints=[c2],
    ),
    Domain.from_lists(
        # combination of linear equality and nonlinear inequality
        inputs=[if0, if1, if2, if3, if4, if5, if6, if7],
        outputs=[of1],
        constraints=[c1, c4],
    ),
    Domain.from_lists(
        # all ordered feature types, non-linear inequality
        inputs=[if0, if1, if2, if7],
        outputs=[of1],
        constraints=[c4],
    ),
    Domain.from_lists(inputs=[if2, if4], constraints=[c6], outputs=[of1]),
]


@pytest.mark.parametrize("domain", supported_domains)
def test_ask(domain):
    data_model = data_models.RandomStrategy(domain=domain)
    strategy = strategies.map(data_model=data_model)
    candidates = strategy.ask(3)
    assert len(candidates) == 3
    assert domain.constraints.is_fulfilled(candidates).all()


def test_rejection_sampler_not_converged():
    data_model = data_models.RandomStrategy(
        domain=supported_domains[-2],
        num_base_samples=4,
        max_iters=2,
    )
    sampler = strategies.RandomStrategy(data_model=data_model)
    with pytest.raises(
        ValueError,
        match="Maximum iterations exceeded in rejection sampling.",
    ):
        sampler.ask(128)


def test_interpoint():
    domain = Domain.from_lists(
        inputs=[if1, if2, if3],
        constraints=[InterpointEqualityConstraint(features=["if1"], multiplicity=3)],
    )
    data_model = data_models.RandomStrategy(domain=domain)
    sampler = strategies.RandomStrategy(data_model=data_model)
    sampler.ask(9)


def test_all_fixed():
    if1 = ContinuousInput(
        bounds=(0, 1),
        key="if1",
    )
    if4 = ContinuousInput(
        bounds=(0.1, 0.1),
        key="if4",
    )
    domain = Domain.from_lists(
        inputs=[if1, if4],
        constraints=[
            LinearEqualityConstraint(
                features=["if1", "if4"],
                coefficients=[1.0, 1.0],
                rhs=1.0,
            ),
        ],
    )
    data_model = data_models.RandomStrategy(domain=domain)
    sampler = strategies.RandomStrategy(data_model=data_model)
    with pytest.warns(UserWarning):
        sampler.ask(2)


def test_nchoosek():
    if1 = ContinuousInput(
        bounds=(0, 1),
        key="if1",
    )
    if2 = ContinuousInput(
        bounds=(0, 1),
        key="if2",
    )
    if3 = ContinuousInput(
        bounds=(0, 1),
        key="if3",
    )
    if4 = ContinuousInput(
        bounds=(0.1, 0.1),
        key="if4",
    )

    if6 = CategoricalInput(
        categories=["a", "b", "c"],
        allowed=[False, True, False],
        key="if6",
    )
    If7 = ContinuousInput(bounds=(1, 1), key="If7")

    c2 = LinearInequalityConstraint.from_greater_equal(
        features=["if1", "if2", "if3"],
        coefficients=[1.0, 1.0, 1.0],
        rhs=0.2,
    )

    c6 = NChooseKConstraint(
        features=["if1", "if2", "if3"],
        min_count=1,
        max_count=2,
        none_also_valid=False,
    )
    c7 = LinearEqualityConstraint(
        features=["if1", "if2", "if3"],
        coefficients=[1.0, 1.0, 1.0],
        rhs=1.0,
    )
    domain = Domain.from_lists(
        inputs=[if1, if2, if3, if4, if6, If7],
        constraints=[c6, c2, c7],
    )
    data_model = data_models.RandomStrategy(domain=domain)
    sampler = strategies.RandomStrategy(data_model=data_model)
    samples = sampler.ask(50)
    assert len(samples) == 50


def test_allow_zero_without_nchoosek():
    """Test random sampling with allow_zero features but no NChooseK constraint."""
    if1 = ContinuousInput(bounds=(0.1, 1), key="if1", allow_zero=True)
    if2 = ContinuousInput(bounds=(0.1, 1), key="if2", allow_zero=True)
    if3 = ContinuousInput(bounds=(0.1, 1), key="if3")
    domain = Domain.from_lists(inputs=[if1, if2, if3])
    data_model = data_models.RandomStrategy(domain=domain)
    sampler = strategies.RandomStrategy(data_model=data_model)
    samples = sampler.ask(50)
    assert len(samples) == 50
    # if3 should never be zero (not allow_zero)
    assert (samples["if3"] != 0.0).all()
    # if1 and if2 should have some zeros (allow_zero)
    assert (samples["if1"] == 0.0).any() or (samples["if2"] == 0.0).any()


def test_allow_zero_with_nchoosek():
    """Test that allow_zero features already in NChooseK don't get duplicate groups."""
    if1 = ContinuousInput(bounds=(0, 1), key="if1")
    if2 = ContinuousInput(bounds=(0, 1), key="if2")
    if3 = ContinuousInput(bounds=(0, 1), key="if3")
    if4 = ContinuousInput(bounds=(0.1, 1), key="if4", allow_zero=True)
    c = NChooseKConstraint(
        features=["if1", "if2", "if3"],
        min_count=1,
        max_count=2,
        none_also_valid=False,
    )
    domain = Domain.from_lists(inputs=[if1, if2, if3, if4], constraints=[c])
    data_model = data_models.RandomStrategy(domain=domain)
    sampler = strategies.RandomStrategy(data_model=data_model)
    samples = sampler.ask(50)
    assert len(samples) == 50
    # At most 2 features should be non-zero per sample (from NChooseK)
    nonzero_counts = (samples[["if1", "if2", "if3"]] != 0.0).sum(axis=1)
    assert (nonzero_counts >= 1).all()
    assert (nonzero_counts <= 2).all()
    # if4 (allow_zero, not in NChooseK) should have some zeros
    assert (samples["if4"] == 0.0).any()


def test_sample_from_polytope():
    if1 = ContinuousInput(
        bounds=(0, 1),
        key="if1",
    )
    if2 = ContinuousInput(
        bounds=(0, 1),
        key="if2",
    )
    c2 = LinearInequalityConstraint.from_greater_equal(
        features=["if1", "if2"],
        coefficients=[1.0, 1.0],
        rhs=0.8,
    )
    domain = Domain.from_lists(
        inputs=[if1, if2],
        constraints=[c2],
    )
    samples = strategies.RandomStrategy._sample_from_polytope(domain, 5)
    samples2 = strategies.RandomStrategy._sample_from_polytope(domain, 5, seed=42)
    samples3 = strategies.RandomStrategy._sample_from_polytope(domain, 5, seed=42)
    assert_frame_equal(samples2, samples3)
    with pytest.raises(AssertionError):
        assert_frame_equal(samples2, samples)


@pytest.mark.parametrize(
    "sampler,n_samples",
    [
        (SobolSampler(scramble=True), 10),
        (SobolSampler(scramble=False), 10),
        (SobolSampler(optimization="random-cd"), 10),
        (LatinHypercubeSampler(scramble=True), 10),
        (LatinHypercubeSampler(optimization="random-cd"), 9),
        (UniformSampler(), 10),
    ],
)
def test_fallback_samplers(sampler, n_samples):
    test_domain = Domain(
        inputs=Inputs(
            features=[
                ContinuousInput(key="x1", bounds=(0, 1)),
                ContinuousInput(key="x2", bounds=(0, 2)),
                ContinuousInput(key="x3", bounds=(0, 3)),
            ]
        ),
        outputs=Outputs(features=[ContinuousOutput(key="y")]),
    )
    sampler_data_model = data_models.RandomStrategy(
        domain=test_domain, fallback_sampler=sampler
    )
    sampler_strategy = strategies.RandomStrategy(data_model=sampler_data_model)
    candidates = sampler_strategy.ask(n_samples)
    assert len(candidates) == n_samples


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
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=0, n=n_samples
    )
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
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=1, n=2000
    )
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
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=2, n=2000
    )
    unique = set(samples)
    # Each of {a, b} can be on or off independently -> 4 subsets
    assert unique == {(), ("a",), ("b",), ("a", "b")}


def test_sample_valid_nchoosek_features_empty_returns_empty_tuple():
    """Domain without NChooseK and without allow_zero features yields ()."""
    inputs = [ContinuousInput(key="x", bounds=(0, 1))]
    domain = Domain.from_lists(inputs=inputs)
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=3, n=4
    )
    assert samples == [(), (), (), ()]


def test_ask_ignores_progress_callback():
    domain = supported_domains[0]
    strategy = strategies.map(data_models.RandomStrategy(domain=domain))
    events = []
    candidates = strategy.ask(2, progress_callback=events.append)
    assert len(candidates) == 2
    assert events == []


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
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=1, n=500
    )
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
        strategies.RandomStrategy.sample_valid_nchoosek_features(
            domain=domain, seed=1, n=1, max_iters=20
        )


def test_ask_nchoosek_with_mixture_constraint():
    inputs = [ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b", "c", "d"]]
    domain = Domain.from_lists(
        inputs=inputs,
        constraints=[
            LinearEqualityConstraint(
                features=["a", "b", "c", "d"], coefficients=[1] * 4, rhs=1.0
            ),
            NChooseKConstraint(
                features=["a", "b", "c", "d"],
                min_count=0,
                max_count=2,
                none_also_valid=True,
            ),
        ],
    )
    sampler = strategies.RandomStrategy(
        data_model=data_models.RandomStrategy(domain=domain, seed=7)
    )
    samples = sampler.ask(20)
    assert len(samples) == 20
    assert np.allclose(samples[["a", "b", "c", "d"]].sum(axis=1), 1.0, atol=1e-5)
    assert ((samples[["a", "b", "c", "d"]] != 0).sum(axis=1) <= 2).all()


def test_ask_allow_zero_inactive_with_linear_equality():
    """a + s = 0.5 with s in {0} U [1, 2] is only satisfiable with s = 0."""
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(0, 1)),
            ContinuousInput(key="b", bounds=(0, 1)),
            ContinuousInput(key="s", bounds=(1, 2), allow_zero=True),
        ],
        constraints=[
            LinearEqualityConstraint(features=["a", "s"], coefficients=[1, 1], rhs=0.5),
        ],
    )
    sampler = strategies.RandomStrategy(
        data_model=data_models.RandomStrategy(domain=domain, seed=3)
    )
    samples = sampler.ask(10)
    assert (samples["s"] == 0).all()
    assert np.allclose(samples["a"], 0.5, atol=1e-5)


def test_sample_from_polytope_pseudo_fixed_outside_bounds():
    # b is fixed, so a + b = 2.5 reduces to a = 2.0, outside a's bounds
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(0, 1)),
            ContinuousInput(key="b", bounds=(0.5, 0.5)),
            ContinuousInput(key="c", bounds=(0, 1)),
        ],
        constraints=[
            LinearEqualityConstraint(features=["a", "b"], coefficients=[1, 1], rhs=2.5),
        ],
    )
    with pytest.raises(InfeasibilityError):
        strategies.RandomStrategy._sample_from_polytope(domain, 3, seed=1)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ask_single_candidate_nchoosek_mixture(seed):
    """Issue #842: ask(1) must not fail when only some subsets are feasible.

    The empty and singleton subsets cannot reach a+b=1 with caps of 0.6.
    """
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 0.6)) for k in ["a", "b"]],
        constraints=[
            NChooseKConstraint(
                features=["a", "b"], min_count=0, max_count=2, none_also_valid=False
            ),
            LinearEqualityConstraint(features=["a", "b"], coefficients=[1, 1], rhs=1),
        ],
    )
    strategy = strategies.RandomStrategy(
        data_model=data_models.RandomStrategy(
            domain=domain, seed=seed, n_burnin=10, n_thinning=1
        )
    )
    candidates = strategy.ask(1)
    assert len(candidates) == 1
    domain.validate_candidates(candidates, only_inputs=True)


def test_sample_from_polytope_pseudo_fixed_decimal_boundary():
    """Rounding must not push a pseudo-fixed value at its bound out of bounds.

    With b=0, 0.1*a+b=0.3 fixes a at its lower bound of 3 up to roundoff.
    """
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="a", bounds=(3, 4)),
            ContinuousInput(key="b", bounds=(0, 0)),
        ],
        constraints=[
            LinearEqualityConstraint(
                features=["a", "b"], coefficients=[0.1, 1], rhs=0.3
            )
        ],
    )
    candidates = strategies.RandomStrategy._sample_from_polytope(
        domain=domain, n=2, seed=1
    )
    assert np.allclose(candidates["a"], 3)
    domain.validate_candidates(candidates, only_inputs=True)


def _brute_force_nchoosek_sets(keys, constraints):
    """All active sets of `keys` that satisfy every NChooseK constraint, as
    sorted tuples like those `sample_valid_nchoosek_features` returns."""
    valid = []
    for r in range(len(keys) + 1):
        for subset in itertools.combinations(keys, r):
            counts = [len(set(subset) & set(c.features)) for c in constraints]
            if all(
                (c.none_also_valid and n == 0) or c.min_count <= n <= c.max_count
                for c, n in zip(constraints, counts)
            ):
                valid.append(tuple(sorted(subset)))
    return valid


def _assert_uniform(samples, support, rel_tol):
    counts = Counter(samples)
    assert set(counts) == set(support)
    expected = len(samples) / len(support)
    for subset in support:
        assert abs(counts[subset] - expected) / expected < rel_tol, subset


def test_sample_valid_nchoosek_features_uniform_with_overlap():
    """Constraints sharing `b`: drawing `b` via either constraint must not make
    `{b}` more likely than the other allowed sets."""
    constraints = [
        NChooseKConstraint(
            features=["a", "b"], min_count=0, max_count=1, none_also_valid=True
        ),
        NChooseKConstraint(
            features=["b", "c"], min_count=0, max_count=1, none_also_valid=True
        ),
    ]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in "abc"],
        constraints=constraints,
    )
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=0, n=10_000
    )
    support = _brute_force_nchoosek_sets(list("abc"), constraints)
    assert len(support) == 5
    _assert_uniform(samples, support, rel_tol=0.15)


def test_sample_valid_nchoosek_features_tight_overlapping_chain():
    """Four "exactly 2 of 6" constraints, each overlapping the next by four
    features: few unions of independent draws satisfy all of them, but every
    allowed set must still be drawn, uniformly."""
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
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=0, n=10_200
    )
    support = _brute_force_nchoosek_sets(keys, constraints)
    assert len(support) == 51
    _assert_uniform(samples, support, rel_tol=0.3)


def test_sample_valid_nchoosek_features_none_also_valid_with_overlap():
    constraints = [
        NChooseKConstraint(
            features=["a", "b", "c"], min_count=2, max_count=2, none_also_valid=True
        ),
        NChooseKConstraint(
            features=["c", "d"], min_count=1, max_count=1, none_also_valid=True
        ),
    ]
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=k, bounds=(0, 1)) for k in "abcd"],
        constraints=constraints,
    )
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=0, n=5_000
    )
    support = _brute_force_nchoosek_sets(list("abcd"), constraints)
    assert () in support
    _assert_uniform(samples, support, rel_tol=0.2)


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
        strategies.RandomStrategy.sample_valid_nchoosek_features(
            domain=domain, seed=0, n=1
        )


def test_sample_valid_nchoosek_features_unchanged_without_overlap():
    """Without shared features the draws, and therefore seeded results, are the
    same as before overlapping constraints were sampled exactly."""
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key=f"x{i}", bounds=(0, 1)) for i in range(6)]
        + [ContinuousInput(key="z", bounds=(0.1, 1), allow_zero=True)],
        constraints=[
            NChooseKConstraint(
                features=["x0", "x1", "x2"],
                min_count=1,
                max_count=2,
                none_also_valid=False,
            ),
            NChooseKConstraint(
                features=["x3", "x4", "x5"],
                min_count=2,
                max_count=2,
                none_also_valid=True,
            ),
        ],
    )
    samples = strategies.RandomStrategy.sample_valid_nchoosek_features(
        domain=domain, seed=7, n=6
    )
    assert samples == [
        ("x0", "x3", "x5", "z"),
        ("x0", "x3", "x5"),
        ("x0",),
        ("x0", "x2", "x3", "x5", "z"),
        ("x0", "z"),
        ("x2",),
    ]
