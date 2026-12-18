import warnings
from math import nan

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from pydantic import ValidationError
from pytest import fixture

from bofire.data_models.api import Outputs
from bofire.data_models.constraints.api import (
    LinearEqualityConstraint,
    LinearInequalityConstraint,
    NChooseKConstraint,
)
from bofire.data_models.domain.api import Domain
from bofire.data_models.domain.constraints import Constraints
from bofire.data_models.domain.domain import is_numeric
from bofire.data_models.domain.features import Inputs
from bofire.data_models.features.api import (
    CategoricalInput,
    CategoricalOutput,
    ContinuousInput,
    ContinuousOutput,
    Feature,
)
from bofire.data_models.objectives.api import (
    ConstrainedCategoricalObjective,
    MaximizeObjective,
    TargetObjective,
)
from bofire.utils.subdomain import get_subdomain


def test_empty_domain():
    assert Domain() == Domain(
        inputs=Inputs(),
        outputs=Outputs(),
        constraints=Constraints(),
    )


obj = TargetObjective(target_value=1, steepness=2, tolerance=3)

if_ = CategoricalInput(key="if", categories=["a", "b"])
of_ = ContinuousOutput(key="of", objective=obj)
if1 = ContinuousInput(key="f1", bounds=(0, 10))
if1_ = ContinuousInput(key="f1", bounds=(0, 1))
if2 = ContinuousInput(key="f2", bounds=(0, 10))
of1 = ContinuousOutput(key="f1", objective=obj)
of1_ = ContinuousOutput(key="f1", objective=obj)
of2 = ContinuousOutput(key="f2", objective=obj)
of3 = ContinuousOutput(key="of3", objective=obj)


@fixture
def input_list():
    return [
        ContinuousInput(key="ci1", bounds=(0, 1)),
        ContinuousInput(key="ci2", bounds=(0, 1)),
    ]


@fixture
def output_list():
    objective = TargetObjective(target_value=1, steepness=2, tolerance=3)
    return [
        ContinuousOutput(key="co1", objective=objective),
        ContinuousOutput(key="co2", objective=objective),
    ]


@fixture
def constraint_list(input_list):
    return [
        LinearEqualityConstraint(
            features=[inp.key for inp in input_list],
            coefficients=[1.0] * len(input_list),
            rhs=11,
        ),
    ]


def test_domain_accepts_single_feature_and_constraint():
    """Single Input/Output/Constraint instances should be wrapped into containers."""
    input_a = ContinuousInput(key="x1", bounds=(0, 1))
    input_b = ContinuousInput(key="x2", bounds=(0, 1))
    single_output = ContinuousOutput(key="y", objective=obj)
    single_constraint = LinearEqualityConstraint(
        features=["x1", "x2"], coefficients=[1.0, 1.0], rhs=0.5
    )
    domain_single_output = Domain(
        inputs=[input_a, input_b],
        outputs=single_output,
        constraints=single_constraint,
    )
    assert domain_single_output.outputs == Outputs(features=[single_output])
    assert domain_single_output.constraints == Constraints(
        constraints=[single_constraint]
    )
    domain_single_input = Domain(inputs=input_a)
    assert domain_single_input.inputs == Inputs(features=[input_a])


def test_from_lists(input_list, output_list, constraint_list):
    assert Domain.from_lists(
        inputs=input_list,
        outputs=output_list,
        constraints=constraint_list,
    ) == Domain(
        inputs=Inputs(features=input_list),
        outputs=Outputs(features=output_list),
        constraints=Constraints(constraints=constraint_list),
    )


@pytest.mark.parametrize(
    "inputs, outputs, constraints",
    [
        (
            [if1, if2],
            [of3],
            [
                NChooseKConstraint(
                    features=["f1", "f2"],
                    min_count=0,
                    max_count=1,
                    none_also_valid=True,
                ),
            ],
        ),
        (
            [if1, if2],
            [],
            [
                NChooseKConstraint(
                    features=["f1", "f2"],
                    min_count=0,
                    max_count=2,
                    none_also_valid=True,
                ),
            ],
        ),
    ],
)
def test_valid_constraints_in_domain(outputs, inputs, constraints):
    Domain(
        inputs=inputs,
        outputs=outputs,
        constraints=constraints,
    )


@pytest.mark.parametrize(
    "min_count, bounds, expected_keys",
    [
        (1, [(0, 1), (0, 1)], ["x1", "x2"]),
        (1, [(0, 1), (0.1, 1)], ["x1"]),
        (0, [(0, 1), (0, 1)], []),
        (1, [(0.1, 1), (0.1, 1)], []),
    ],
)
def test_nchoosek_zero_lower_bound_warning(min_count, bounds, expected_keys):
    inputs = [
        ContinuousInput(key=f"x{i}", bounds=bound, allow_zero=bound[0] > 0)
        for i, bound in enumerate(bounds, start=1)
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Domain.from_lists(
            inputs=inputs,
            constraints=[
                NChooseKConstraint(
                    features=["x1", "x2"],
                    min_count=min_count,
                    max_count=2,
                    none_also_valid=False,
                )
            ],
        )
    matching = [w for w in caught if "zero lower bound" in str(w.message)]
    assert len(matching) == bool(expected_keys)
    if expected_keys:
        message = str(matching[0].message)
        assert all(key in message for key in expected_keys)
        assert "min_count=0" in message
        assert "allow_zero=True" in message


@pytest.mark.parametrize(
    "inputs, outputs, constraints",
    [
        (
            [],
            [],
            [
                NChooseKConstraint(
                    features=["x", "t55"],
                    min_count=0,
                    max_count=1,
                    none_also_valid=True,
                ),
            ],
        ),
        (
            [if1],
            [],
            [
                NChooseKConstraint(
                    features=["f1", "x"],
                    min_count=0,
                    max_count=2,
                    none_also_valid=True,
                ),
            ],
        ),
        (
            [],
            [of1],
            [
                NChooseKConstraint(
                    features=["f1", "x"],
                    min_count=0,
                    max_count=1,
                    none_also_valid=True,
                ),
            ],
        ),
        (
            [if1],
            [of1],
            [
                NChooseKConstraint(
                    features=["f1", "f2"],
                    min_count=0,
                    max_count=1,
                    none_also_valid=True,
                ),
            ],
        ),
    ],
)
def test_unknown_features_in_domain(outputs, inputs, constraints):
    with pytest.raises(ValidationError):
        Domain.from_lists(
            inputs=inputs,
            outputs=outputs,
            constraints=constraints,
        )


data = pd.DataFrame.from_dict(
    {
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "out1": [nan, 1.0, 2.0, 3.0, nan, nan],
        "out2": [nan, 1.0, 2.0, 3.0, 4.0, 5.0],
        "valid_out1": [1, 0, 1, 1, 1, 1],
        "valid_out2": [1, 1, 0, 1, 1, 0],
    },
)

if1 = ContinuousInput(key="x1", bounds=(1, 10))
if2 = ContinuousInput(key="x2", bounds=(1, 10))

of1 = ContinuousOutput(key="out1", objective=obj)
of2 = ContinuousOutput(key="out2", objective=obj)

c1 = LinearEqualityConstraint(features=["x1", "x2"], coefficients=[5, 5], rhs=15.0)

of1_ = ContinuousOutput(key="out3", objective=None)
of2_ = ContinuousOutput(key="out4", objective=None)

domain = Domain(
    inputs=Inputs(features=[if1, if2]),
    outputs=Outputs(features=[of1, of2]),
)
domain2 = Domain(
    inputs=Inputs(features=[if1, if2]),
    outputs=Outputs(features=[of1, of2]),
    constraints=Constraints(constraints=[c1]),
)


def test_coerce_invalids():
    domain = Domain(
        inputs=Inputs(features=[if1, if2]),
        outputs=Outputs(features=[of1, of2]),
    )
    experiments = domain.coerce_invalids(data)
    expected = pd.DataFrame.from_dict(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "out1": [nan, nan, 2.0, 3.0, nan, nan],
            "out2": [nan, 1.0, nan, 3.0, 4.0, nan],
            "valid_out1": [1, 0, 1, 1, 1, 1],
            "valid_out2": [1, 1, 0, 1, 1, 0],
        },
    )
    assert_frame_equal(experiments, expected, check_dtype=False)


@pytest.mark.parametrize("method", ["mean", "median"])
def test_aggregate_by_duplicates_no_continuous(method):
    full = pd.DataFrame.from_dict(
        {
            "x1": ["a", "b", "c", "a"],
            "x2": ["b", "b", "c", "b"],
            "out1": [4.0, 5.0, 6.0, 3.0],
            "out2": [-4.0, -5.0, -6.0, -3.0],
            "valid_out1": [1, 1, 1, 1],
            "valid_out2": [1, 1, 1, 1],
        },
    )
    expected_aggregated = pd.DataFrame.from_dict(
        {
            "labcode": ["1-4", "2", "3"],
            "x1": ["a", "b", "c"],
            "x2": ["b", "b", "c"],
            "out1": [3.5, 5.0, 6.0],
            "out2": [-3.5, -5.0, -6.0],
            "valid_out1": [1, 1, 1],
            "valid_out2": [1, 1, 1],
        },
    )
    domain = Domain(
        inputs=Inputs(
            features=[
                CategoricalInput(key="x1", categories=["a", "b", "c"]),
                CategoricalInput(key="x2", categories=["a", "b", "c"]),
            ],
        ),
        outputs=Outputs(features=[of1, of2]),
    )
    aggregated, duplicated_labcodes = domain.aggregate_by_duplicates(
        full,
        prec=2,
        method=method,
    )
    assert duplicated_labcodes == [["1", "4"]]
    assert_frame_equal(
        aggregated,
        expected_aggregated,
        check_dtype=False,
        check_like=True,
    )


@pytest.mark.parametrize("method", ["mean", "median"])
def test_aggregate_by_duplicates(method):
    # dataframe with duplicates
    full = pd.DataFrame.from_dict(
        {
            "x1": [1.0, 2.0, 3.0, 1.0],
            "x2": [1.0, 2.0, 3.0, 1.0],
            "out1": [4.0, 5.0, 6.0, 3.0],
            "out2": [-4.0, -5.0, -6.0, -3.0],
            "valid_out1": [1, 1, 1, 1],
            "valid_out2": [1, 1, 1, 1],
        },
    )
    expected_aggregated = pd.DataFrame.from_dict(
        {
            "labcode": ["1-4", "2", "3"],
            "x1": [1.0, 2.0, 3.0],
            "x2": [1.0, 2.0, 3.0],
            "out1": [3.5, 5.0, 6.0],
            "out2": [-3.5, -5.0, -6.0],
            "valid_out1": [1, 1, 1],
            "valid_out2": [1, 1, 1],
        },
    )
    domain = Domain(
        inputs=Inputs(features=[if1, if2]),
        outputs=Outputs(features=[of1, of2]),
    )
    aggregated, duplicated_labcodes = domain.aggregate_by_duplicates(
        full,
        prec=2,
        method=method,
    )
    assert duplicated_labcodes == [["1", "4"]]
    assert_frame_equal(
        aggregated,
        expected_aggregated,
        check_dtype=False,
        check_like=True,
    )
    # dataset without duplicates
    full = pd.DataFrame.from_dict(
        {
            "x1": [1.0, 2.0, 3.0, 4.0],
            "x2": [1.0, 2.0, 3.0, 4.0],
            "out1": [4.0, 5.0, 6.0, 3.0],
            "out2": [-4.0, -5.0, -6.0, -3.0],
            "valid_out1": [1, 1, 1, 1],
            "valid_out2": [1, 1, 1, 1],
        },
    )
    expected_aggregated = pd.DataFrame.from_dict(
        {
            "labcode": ["0", "1", "2", "3"],
            "x1": [1.0, 2.0, 3.0, 4.0],
            "x2": [1.0, 2.0, 3.0, 4.0],
            "out1": [4.0, 5.0, 6.0, 3.0],
            "out2": [-4.0, -5.0, -6.0, -3.0],
            "valid_out1": [1, 1, 1, 1],
            "valid_out2": [1, 1, 1, 1],
        },
    )
    domain = Domain(
        inputs=Inputs(features=[if1, if2]),
        outputs=Outputs(features=[of1, of2]),
    )
    aggregated, duplicated_labcodes = domain.aggregate_by_duplicates(
        full,
        prec=2,
        method=method,
    )
    assert duplicated_labcodes == []


def test_aggregate_by_duplicates_error():
    full = pd.DataFrame.from_dict(
        {
            "x1": [1.0, 2.0, 3.0, 1.0],
            "x2": [1.0, 2.0, 3.0, 1.0],
            "out1": [4.0, 5.0, 6.0, 3.0],
            "out2": [-4.0, -5.0, -6.0, -3.0],
            "valid_out1": [1, 1, 1, 1],
            "valid_out2": [1, 1, 1, 1],
        },
    )
    domain = Domain(
        inputs=Inputs(features=[if1, if2]),
        outputs=Outputs(features=[of1, of2]),
    )
    with pytest.raises(ValueError, match="Unknown aggregation type provided: 25"):
        domain.aggregate_by_duplicates(full, prec=2, method="25")


def _categorical_output(key: str, categories) -> CategoricalOutput:
    return CategoricalOutput(
        key=key,
        categories=list(categories),
        objective=ConstrainedCategoricalObjective(
            categories=list(categories),
            desirability=[True] + [False] * (len(categories) - 1),
        ),
    )


def test_aggregate_by_duplicates_with_categorical_output_matching():
    """Duplicates that agree on the categorical output merge cleanly.

    The continuous output is averaged; the categorical output label is
    preserved."""
    full = pd.DataFrame.from_dict(
        {
            "x1": [1.0, 2.0, 3.0, 1.0],
            "x2": [1.0, 2.0, 3.0, 1.0],
            "out1": [4.0, 5.0, 6.0, 3.0],
            "color": ["red", "blue", "blue", "red"],
            "valid_out1": [1, 1, 1, 1],
            "valid_color": [1, 1, 1, 1],
        },
    )
    expected = pd.DataFrame.from_dict(
        {
            "labcode": ["1-4", "2", "3"],
            "x1": [1.0, 2.0, 3.0],
            "x2": [1.0, 2.0, 3.0],
            "out1": [3.5, 5.0, 6.0],
            "color": ["red", "blue", "blue"],
            "valid_out1": [1, 1, 1],
            "valid_color": [1, 1, 1],
        },
    )
    domain = Domain(
        inputs=Inputs(features=[if1, if2]),
        outputs=Outputs(features=[of1, _categorical_output("color", ["red", "blue"])]),
    )
    aggregated, duplicated_labcodes = domain.aggregate_by_duplicates(
        full,
        prec=2,
    )
    assert duplicated_labcodes == [["1", "4"]]
    assert_frame_equal(aggregated, expected, check_dtype=False, check_like=True)


def test_aggregate_by_duplicates_with_categorical_output_conflict():
    """Duplicates that disagree on the categorical output are resolved by
    majority vote. Ties resolve randomly among the tied values."""
    full = pd.DataFrame.from_dict(
        {
            # rows 0-2 share inputs (1.0, 1.0) with two reds and one blue
            #   -> majority "red"
            # rows 3-4 share inputs (2.0, 2.0) with one red and one blue
            #   -> tie, random pick among the tied labels
            # row 5 is a singleton
            "x1": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
            "x2": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
            "out1": [4.0, 3.0, 5.0, 5.0, 6.0, 7.0],
            "color": ["red", "red", "blue", "red", "blue", "blue"],
            "valid_out1": [1, 1, 1, 1, 1, 1],
            "valid_color": [1, 1, 1, 1, 1, 1],
        },
    )
    domain = Domain(
        inputs=Inputs(features=[if1, if2]),
        outputs=Outputs(features=[of1, _categorical_output("color", ["red", "blue"])]),
    )
    aggregated, duplicated_labcodes = domain.aggregate_by_duplicates(
        full,
        prec=2,
    )

    expected_without_tie = pd.DataFrame.from_dict(
        {
            "labcode": ["1-2-3", "6"],
            "x1": [1.0, 3.0],
            "x2": [1.0, 3.0],
            "out1": [4.0, 7.0],
            "color": ["red", "blue"],
            "valid_out1": [1, 1],
            "valid_color": [1, 1],
        },
    )
    assert duplicated_labcodes == [["1", "2", "3"], ["4", "5"]]
    assert_frame_equal(
        aggregated.loc[aggregated["labcode"].isin(["1-2-3", "6"])].reset_index(
            drop=True
        ),
        expected_without_tie,
        check_dtype=False,
        check_like=True,
    )

    tie_row = aggregated.loc[aggregated["labcode"] == "4-5"].squeeze()
    assert tie_row["x1"] == 2.0
    assert tie_row["x2"] == 2.0
    assert tie_row["out1"] == 5.5
    assert tie_row["color"] in {"red", "blue"}
    assert tie_row["valid_out1"] == 1
    assert tie_row["valid_color"] == 1


def test_aggregate_by_duplicates_prec_rounds_inputs():
    """The `prec` argument actually rounds continuous inputs before grouping:
    rows that differ only below the precision threshold collapse together;
    rows that differ at or above it stay separate."""
    full = pd.DataFrame.from_dict(
        {
            "x1": [1.0001, 1.0002, 1.01, 2.0],
            "x2": [1.0, 1.0, 1.0, 2.0],
            "out1": [10.0, 20.0, 30.0, 40.0],
            "out2": [-10.0, -20.0, -30.0, -40.0],
            "valid_out1": [1, 1, 1, 1],
            "valid_out2": [1, 1, 1, 1],
        },
    )
    domain = Domain(
        inputs=Inputs(features=[if1, if2]),
        outputs=Outputs(features=[of1, of2]),
    )

    # prec=3: 1.0001 and 1.0002 both round to 1.000 -> merged.
    #         1.01 stays distinct.
    aggregated, dup = domain.aggregate_by_duplicates(full, prec=3)
    assert dup == [["1", "2"]]
    assert len(aggregated) == 3
    # rounded inputs are returned, not the originals
    assert sorted(aggregated["x1"].tolist()) == [1.0, 1.01, 2.0]

    # prec=4: 1.0001 and 1.0002 stay distinct -> nothing aggregates.
    aggregated, dup = domain.aggregate_by_duplicates(full, prec=4)
    assert dup == []
    assert len(aggregated) == 4


domain = Domain(
    inputs=Inputs(features=[if1, if2]),
    outputs=Outputs(features=[of1, of2, of1_, of2_]),
)


@pytest.mark.parametrize(
    "domain, feature_keys",
    [
        (domain, ["x1", "x2", "out1", "out2"]),
        (domain, ["x1", "x2", "out1"]),
        (domain, ["x1", "x2", "out1", "out3"]),
        (domain, ["x1", "out1", "out3", "out4"]),
        (domain2, ["x1", "x2", "out1", "out2"]),
    ],
)
def test_get_subdomain(domain, feature_keys):
    subdomain = get_subdomain(domain, feature_keys)
    assert (subdomain.inputs + subdomain.outputs).get_keys(Feature) == feature_keys


@pytest.mark.parametrize(
    "domain, output_feature_keys",
    [
        (domain, []),
        (domain, ["out1", "out2"]),
        (domain, ["x1", "x2"]),
        (domain, ["out1", "f1"]),
        (domain2, ["x1", "out1", "out2"]),
    ],
)
def test_get_subdomain_invalid(domain, output_feature_keys):
    with pytest.raises((AssertionError, ValueError, KeyError)):
        get_subdomain(domain, output_feature_keys)


@pytest.mark.parametrize(
    "df, expected",
    [
        (
            pd.DataFrame(
                {
                    "col": [1, 2, 10, np.nan, "a"],
                    "col2": ["a", 10, 30, 40, 50],
                    "col3": [1, 2, 3, 4, 5.0],
                },
            ),
            False,
        ),
        (
            pd.DataFrame(
                {
                    "col": [1, 2, 10, np.nan, 6],
                    "col2": [5, 10, 30, 40, 50],
                    "col3": [1, 2, 3, 4, 5.0],
                },
            ),
            False,
        ),
        (
            pd.DataFrame(
                {
                    "col": [1, 2, 10, 7.0, 6],
                    "col2": [5, 10, 30, 40, 50],
                    "col3": [1, 2, 3, 4, 5.0],
                },
            ),
            True,
        ),
        (
            pd.Series([1, 2, 10, 7.0, 6]),
            True,
        ),
        (
            pd.Series([1, 2, "abc", 7.0, 6]),
            False,
        ),
    ],
)
def test_is_numeric(df, expected):
    assert is_numeric(df) == expected


def test_is_fulfilled():
    domain = Domain(
        inputs=[
            ContinuousInput(key="x1", bounds=(0, 0.8)),
            ContinuousInput(key="x2", bounds=(0, 1)),
        ],
        constraints=[
            LinearInequalityConstraint(
                features=["x1", "x2"],
                coefficients=[1.0, 1.0],
                rhs=1.0,
            ),
        ],
    )
    experiments = pd.DataFrame(
        {
            "x1": [0.5, 0.9, 0.6],
            "x2": [0.4, 0.05, 0.6],
        },
        index=[0, 2, 5],
    )
    assert_series_equal(
        domain.is_fulfilled(experiments),
        pd.Series([True, False, False], index=experiments.index),
    )


def test_domain_to_description():
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key="x", bounds=(0, 1))],
        outputs=[ContinuousOutput(key="y", objective=MaximizeObjective())],
    )
    assert domain.to_description() == "\n## Objectives\n- y: Maximize"


def test_domain_to_description_with_context():
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key="x", bounds=(0, 1))],
        outputs=[ContinuousOutput(key="y", objective=MaximizeObjective())],
    )
    domain.context = "Optimizing a reaction"
    assert domain.to_description() == (
        "## Problem Context\nOptimizing a reaction\n\n## Objectives\n- y: Maximize"
    )


def test_domain_to_description_with_constraints():
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key="x1", bounds=(0, 1)),
            ContinuousInput(key="x2", bounds=(0, 1)),
        ],
        outputs=[ContinuousOutput(key="y", objective=MaximizeObjective())],
        constraints=[
            LinearInequalityConstraint(
                features=["x1", "x2"],
                coefficients=[1.0, 1.0],
                rhs=1.5,
                context="Budget constraint",
            )
        ],
    )
    assert domain.to_description() == (
        "\n## Objectives\n- y: Maximize\n"
        "\n## Constraints (candidates MUST satisfy all of these)\n"
        "- 1.0*x1 + 1.0*x2 <= 1.5 — Budget constraint"
    )
