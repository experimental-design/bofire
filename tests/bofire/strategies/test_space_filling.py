import numpy as np
import pytest
from pandas import DataFrame, concat
from pandas.testing import assert_frame_equal

import bofire.data_models.strategies.api as data_models
import bofire.strategies.api as strategies
from bofire.data_models.constraints.api import (
    LinearEqualityConstraint,
    LinearInequalityConstraint,
    NChooseKConstraint,
    NonlinearEqualityConstraint,
    NonlinearInequalityConstraint,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import ContinuousInput
from bofire.data_models.strategies.doe import SpaceFillingCriterion


pytest.importorskip("pounce")

inputs = [ContinuousInput(key=f"if{i}", bounds=(0, 1)) for i in range(1, 4)]
c1 = LinearInequalityConstraint(
    features=["if1", "if2", "if3"],
    coefficients=[1, 1, 1],
    rhs=1,
)
c2 = LinearEqualityConstraint(
    features=["if1", "if2", "if3"],
    coefficients=[1, 1, 1],
    rhs=1,
)
c3 = NonlinearEqualityConstraint(
    expression="if1**2 + if2**2 - if3",
    features=["if1", "if2", "if3"],
)
c4 = NonlinearInequalityConstraint(
    expression="if1**2 + if2**2 - if3",
    features=["if1", "if2", "if3"],
)
c5 = NChooseKConstraint(
    features=["if1", "if2", "if3"],
    min_count=0,
    max_count=1,
    none_also_valid=True,
)


domains = [
    Domain.from_lists(inputs=inputs, constraints=[c1]),
    Domain.from_lists(inputs=inputs, constraints=[c2]),
    Domain.from_lists(inputs=inputs, constraints=[c3]),
    Domain.from_lists(inputs=inputs, constraints=[c4]),
    Domain.from_lists(inputs=inputs, constraints=[c5]),
]


@pytest.mark.parametrize(
    "domain, num_samples",
    [(domain, candidate_count) for domain in domains for candidate_count in [1, 16]],
)
def test_ask(domain, num_samples):
    data_model = data_models.DoEStrategy(
        domain=domain,
        criterion=SpaceFillingCriterion(),
        optimizer_options={"max_iter": 300, "print_level": 0},
    )
    sampler = strategies.DoEStrategy(data_model=data_model)
    samples = sampler.ask(num_samples)
    assert len(samples) == num_samples


test_ask(domain=domains[0], num_samples=1)


def test_ask_pending_candidates():
    data_model = data_models.DoEStrategy(
        domain=domains[0],
        criterion=SpaceFillingCriterion(),
        optimizer_options={"max_iter": 300, "print_level": 0},
    )
    sampler = strategies.DoEStrategy(data_model=data_model)
    pending_candidates = sampler.ask(2, add_pending=True)
    samples = sampler.ask(1)
    assert len(samples) == 1
    all_samples = concat(
        [samples, pending_candidates],
        axis=0,
        ignore_index=True,
    ).drop_duplicates()
    assert len(all_samples) == 3


def test_ask_repeated_calls_advance_seed():
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="x1", bounds=(0, 1)),
            ContinuousInput(key="x2", bounds=(0, 1)),
        ],
        constraints=[
            LinearEqualityConstraint(
                features=["x1", "x2"],
                coefficients=[1, 1],
                rhs=1,
            )
        ],
    )
    existing = DataFrame({"x1": [0.5, 0.0], "x2": [0.5, 1.0]})
    data_model = data_models.DoEStrategy(
        domain=domain,
        criterion=SpaceFillingCriterion(),
        return_fixed_candidates=False,
        seed=0,
    )
    strategy = strategies.DoEStrategy(data_model=data_model)
    strategy.set_candidates(existing)

    calls_1 = [strategy.ask(candidate_count=1) for _ in range(6)]
    unique_1 = {
        tuple(np.round(df.iloc[0][["x1", "x2"]].to_numpy(dtype=float), 6))
        for df in calls_1
    }
    assert len(unique_1) > 1

    # A second strategy with the same seed reproduces the same sequence of draws.
    replay = strategies.DoEStrategy(data_model=data_model)
    replay.set_candidates(existing)
    for expected in calls_1[:2]:
        assert_frame_equal(replay.ask(candidate_count=1), expected)

    batches = [strategy.ask(candidate_count=10) for _ in range(2)]
    unique_10 = {
        tuple(np.round(row, 6))
        for batch in batches
        for row in batch[["x1", "x2"]].to_numpy(dtype=float)
    }
    assert len(unique_10) > 10
