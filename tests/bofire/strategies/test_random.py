import warnings

import numpy as np
import pandas as pd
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
from bofire.data_models.constraints.constraint import ConstraintNotFulfilledError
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


@pytest.mark.parametrize("constraint_kind", ["nchoosek", "linear"])
def test_ask_constraint_validation_policy(constraint_kind, monkeypatch):
    features = ["x1", "x2"]
    constraint = (
        NChooseKConstraint(
            features=features, min_count=2, max_count=2, none_also_valid=False
        )
        if constraint_kind == "nchoosek"
        else LinearEqualityConstraint(features=features, coefficients=[1, 1], rhs=2)
    )
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key=key, bounds=(0.1, 1), allow_zero=True)
            for key in features
        ],
        constraints=[constraint],
    )
    strategy = strategies.map(data_models.RandomStrategy(domain=domain))
    invalid = pd.DataFrame({"x1": [1.0], "x2": [0.0]})
    monkeypatch.setattr(strategy, "_ask", lambda **kwargs: invalid)

    with pytest.raises(ConstraintNotFulfilledError):
        strategy.ask(1)
    with pytest.warns(UserWarning, match="Not all constraints are fulfilled"):
        candidates = strategy.ask(1, raise_validation_error=False)
    assert_frame_equal(candidates, invalid)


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


def test_ask_ignores_progress_callback():
    domain = supported_domains[0]
    strategy = strategies.map(data_models.RandomStrategy(domain=domain))
    events = []
    candidates = strategy.ask(2, progress_callback=events.append)
    assert len(candidates) == 2
    assert events == []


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
