import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import bofire.strategies.api as strategies
from bofire.data_models.domain.api import Domain, Inputs
from bofire.data_models.features.api import (
    CategoricalInput,
    ContinuousInput,
    DiscreteInput,
)
from bofire.data_models.strategies.api import FractionalFactorialStrategy


def test_FractionalFactorialStrategy_ask():
    # standard behavior
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None).sort_values(by=["a", "b"]).reset_index(drop=True)
    assert len(candidates) == 5
    assert_frame_equal(
        pd.DataFrame(
            {
                "a": [0.0, 1.0, 0.0, 1.0, 0.5],
                "b": [-2.0, -2.0, 8.0, 8.0, 3.0],
            },
        )
        .sort_values(by=["a", "b"])
        .reset_index(drop=True),
        candidates,
    )
    # with repetitions
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
        n_repetitions=2,
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 9
    # with repetitions and 2 center points
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
        n_repetitions=2,
        n_center=2,
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 10
    # no center point, 1 repetition
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
        n_repetitions=1,
        n_center=0,
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 4
    # with number of generators
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    ContinuousInput(key="c", bounds=(0, 1)),
                    ContinuousInput(key="d", bounds=(0, 1)),
                ],
            ),
        ),
        n_repetitions=1,
        n_center=0,
        n_generators=1,
    )
    strategy = strategies.map(strategy_data)
    candidates_auto = strategy.ask(None)
    assert len(candidates_auto) == 8
    # with number of generators
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    ContinuousInput(key="c", bounds=(0, 1)),
                    ContinuousInput(key="d", bounds=(0, 1)),
                ],
            ),
        ),
        n_repetitions=1,
        n_center=0,
        generator="a b c ab",
    )
    strategy = strategies.map(strategy_data)
    candidates_gen = strategy.ask(None)
    with pytest.raises(AssertionError):
        assert_frame_equal(candidates_auto, candidates_gen)
    # here we test a purely categorical space
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    CategoricalInput(key="alpha", categories=["a", "b", "c"]),
                    DiscreteInput(key="beta", values=[1.0, 2, 3.0, 4.0]),
                ],
            ),
        ),
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 12
    # here we test a mixed space
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    CategoricalInput(key="alpha", categories=["a", "b"]),
                ],
            ),
        ),
        n_center=1,
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 10
    # test blocking
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    ContinuousInput(key="c", bounds=(0, 1)),
                    CategoricalInput(key="alpha", categories=["a", "b"]),
                ],
            ),
        ),
        n_center=1,
        n_repetitions=1,
        block_feature_key="alpha",
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 10
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    ContinuousInput(key="c", bounds=(0, 1)),
                    CategoricalInput(key="alpha", categories=["a", "b"]),
                ],
            ),
        ),
        n_center=0,
        n_repetitions=2,
        block_feature_key="alpha",
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 16
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    ContinuousInput(key="c", bounds=(0, 1)),
                    CategoricalInput(
                        key="alpha", categories=["a", "b", "c", "d", "e", "f", "g", "h"]
                    ),
                ],
            ),
        ),
        n_center=0,
        n_repetitions=2,
        block_feature_key="alpha",
    )
    strategy = strategies.map(strategy_data)
    candidates = strategy.ask(None)
    assert len(candidates) == 16


def test_FractionalFactorialStrategy_randomize_runorder():
    # test no randomization
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
        randomize_runorder=False,
    )
    strategy = strategies.map(strategy_data)
    design = strategy.ask(None)
    design2 = strategy.ask(None)
    # test with randomization
    assert_frame_equal(design, design2)
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
        randomize_runorder=True,
        seed=42,
    )
    strategy = strategies.map(strategy_data)
    design = strategy.ask(None)
    design2 = strategy.ask(None)
    with pytest.raises(AssertionError):
        assert_frame_equal(design, design2)
    # test reproducibility with same seed for randomization
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
        randomize_runorder=True,
        seed=42,
    )
    strategy = strategies.map(strategy_data)
    design3 = strategy.ask(None)
    design4 = strategy.ask(None)
    with pytest.raises(AssertionError):
        assert_frame_equal(design3, design4)
    assert_frame_equal(design, design3)
    assert_frame_equal(design2, design4)


def test_FractionalFactorialStrategy_ask_invalid():
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(-2, 8)),
                ],
            ),
        ),
    )
    strategy = strategies.map(strategy_data)
    with pytest.warns(
        UserWarning,
        match="FractionalFactorialStrategy will ignore the specified value of candidate_count. "
        "The strategy automatically determines how many candidates to "
        "propose.",
    ):
        candidates = strategy.ask(7)
    assert len(candidates) == 5


def test_FractionalFactorialStrategy_ask_crosses_categoricals():
    strategy_data = FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    CategoricalInput(key="alpha", categories=["a", "b"]),
                ],
            ),
        ),
        n_center=0,
    )
    candidates = strategies.map(strategy_data).ask(None)
    assert len(candidates) == 8
    assert not candidates.duplicated().any()


def _blocked_strategy_data(n_factors, n_blocks, **kwargs):
    return FractionalFactorialStrategy(
        domain=Domain(
            inputs=Inputs(
                features=[
                    *(
                        ContinuousInput(key=f"x{i}", bounds=(0, 1))
                        for i in range(n_factors)
                    ),
                    CategoricalInput(
                        key="block", categories=[f"b{i}" for i in range(n_blocks)]
                    ),
                ],
            ),
        ),
        block_feature_key="block",
        **kwargs,
    )


@pytest.mark.parametrize(
    "n_factors, n_repetitions, n_blocks, n_generators",
    [
        (3, 1, 4, 0),
        (3, 2, 2, 0),
        (3, 3, 2, 0),
        (3, 4, 2, 0),  # several whole repetitions per block
        (3, 2, 8, 0),  # several blocks per repetition
        (3, 3, 6, 0),
        (5, 1, 4, 0),
        (6, 1, 16, 0),
        (7, 1, 2, 0),
        (4, 2, 8, 1),
    ],
)
def test_FractionalFactorialStrategy_ask_equal_blocks(
    n_factors, n_repetitions, n_blocks, n_generators
):
    strategy_data = _blocked_strategy_data(
        n_factors,
        n_blocks,
        n_repetitions=n_repetitions,
        n_generators=n_generators,
        n_center=1,
    )
    candidates = strategies.map(strategy_data).ask(None)
    n_corners = 2 ** (n_factors - n_generators) * n_repetitions
    assert candidates["block"].value_counts().to_dict() == {
        f"b{i}": n_corners // n_blocks + 1 for i in range(n_blocks)
    }


def test_FractionalFactorialStrategy_ask_blocks_not_possible():
    # the third input is the product of the others, which makes the block generator
    # ABC constant, so that all runs would be in the same block
    strategy_data = _blocked_strategy_data(3, 2, n_generators=1)
    with pytest.raises(ValueError, match="can't be split into 2 blocks of equal size"):
        strategies.map(strategy_data).ask(None)


def test_FractionalFactorialStrategy_get_required_number_of_experiments():
    test_cases = [
        FractionalFactorialStrategy(
            domain=Domain(
                inputs=Inputs(
                    features=[
                        ContinuousInput(key="a", bounds=(0, 1)),
                        ContinuousInput(key="b", bounds=(-2, 8)),
                    ],
                ),
            ),
            n_repetitions=2,
            n_center=2,
        ),
        FractionalFactorialStrategy(
            domain=Domain(
                inputs=Inputs(
                    features=[
                        CategoricalInput(key="alpha", categories=["a", "b", "c"]),
                        DiscreteInput(key="beta", values=[1.0, 2.0, 3.0, 4.0]),
                    ],
                ),
            ),
        ),
        FractionalFactorialStrategy(
            domain=Domain(
                inputs=Inputs(
                    features=[
                        ContinuousInput(key="a", bounds=(0, 1)),
                        ContinuousInput(key="b", bounds=(0, 1)),
                        DiscreteInput(key="beta", values=[1.0, 2.0]),
                        CategoricalInput(key="alpha", categories=["a", "b", "c"]),
                    ],
                ),
            ),
            n_center=1,
        ),
        # Fractional examples: setup by specifying the number of generators
        FractionalFactorialStrategy(
            domain=Domain(
                inputs=Inputs(
                    features=[
                        ContinuousInput(key="a", bounds=(0, 1)),
                        ContinuousInput(key="b", bounds=(0, 1)),
                        ContinuousInput(key="c", bounds=(0, 1)),
                        ContinuousInput(key="d", bounds=(0, 1)),
                    ],
                ),
            ),
            n_repetitions=2,
            n_center=1,
            n_generators=1,
        ),
        FractionalFactorialStrategy(
            domain=Domain(
                inputs=Inputs(
                    features=[
                        ContinuousInput(key="a", bounds=(0, 1)),
                        ContinuousInput(key="b", bounds=(0, 1)),
                        ContinuousInput(key="c", bounds=(0, 1)),
                        ContinuousInput(key="d", bounds=(0, 1)),
                        CategoricalInput(key="alpha", categories=["a", "b"]),
                    ],
                ),
            ),
            n_repetitions=1,
            n_center=1,
            n_generators=1,
        ),
        FractionalFactorialStrategy(
            domain=Domain(
                inputs=Inputs(
                    features=[
                        ContinuousInput(key="a", bounds=(0, 1)),
                        ContinuousInput(key="b", bounds=(0, 1)),
                        ContinuousInput(key="c", bounds=(0, 1)),
                        CategoricalInput(key="alpha", categories=["a", "b"]),
                    ],
                ),
            ),
            n_center=1,
            n_repetitions=1,
            block_feature_key="alpha",
        ),
    ]

    for strategy_data in test_cases:
        strategy = strategies.map(strategy_data)
        assert strategy.get_required_number_of_experiments() == len(strategy.ask(None))
