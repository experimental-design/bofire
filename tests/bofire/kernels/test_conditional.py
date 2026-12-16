from typing import Callable

import pytest
import torch

from bofire.data_models.constraints.condition import (
    NonZeroCondition,
    SelectionCondition,
    ThresholdCondition,
)
from bofire.data_models.kernels.conditional import WedgeKernel
from bofire.data_models.kernels.continuous import LinearKernel, SphericalLinearKernel
from bofire.kernels.conditional import (
    build_indicator_func,
    compute_base_kernel_active_dims,
)
from bofire.kernels.mapper import map as map_kernel


def _get_features_to_idx_mapper(feats: list[str]) -> Callable[[list[str]], list[int]]:
    return lambda ks: list(map(feats.index, ks))


@pytest.mark.parametrize("ard", [True, False])
def test_wedge_with_spherical_base(ard):
    data_model = WedgeKernel(
        base_kernel=SphericalLinearKernel(
            ard=ard, bounds=[(0.0, 1.0)] * 3, features=["f1", "f2"]
        ),
        conditions=[("f1", "indicator", NonZeroCondition())],
    )
    kernel = map_kernel(
        data_model,
        batch_shape=torch.Size(),
        active_dims=[0, 1, 2],
        features_to_idx_mapper=_get_features_to_idx_mapper(["f1", "f2", "indicator"]),
    )
    base_kernel = kernel.base_kernel
    torch.testing.assert_close(
        base_kernel.lengthscale, torch.ones_like(base_kernel.lengthscale)
    )
    assert not base_kernel.lengthscale.requires_grad
    assert kernel.lengthscale.requires_grad

    x = torch.tensor(
        [[0.1, 0.2, 0.0], [0.9, 0.2, 0.0], [0.1, 0.2, 1.0], [0.9, 0.2, 1.0]]
    )
    covariance = kernel(x).to_dense()
    assert torch.isfinite(covariance).all()
    torch.testing.assert_close(covariance[0], covariance[1])
    assert covariance[2, 3] < covariance[2, 2]


def test_build_indicator_func():
    feats = ["f1", "f2", "f3", "f4", "indicator1", "indicator2"]
    conditions = [
        ("f1", "indicator1", ThresholdCondition(threshold=1.0, operator=">")),
        ("f2", "indicator2", SelectionCondition(selection=[5, 10])),
        ("f3", "f3", NonZeroCondition()),
    ]

    indicator_func = build_indicator_func(
        conditions, list(range(len(feats))), _get_features_to_idx_mapper(feats)
    )

    X = torch.tensor(
        [
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],  # all inactive
            [0.0, 0.5, 0.0, 0.0, 1.5, 0.0],  # only f1 active
            [0.5, 0.5, 0.5, 0.0, 2.0, 5.0],  # all active
        ]
    )

    # f4, indicator1, and indicator2 are always active, since they have no conditions
    expected_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1],  # all inactive
            [1, 0, 0, 1, 1, 1],  # only f1 active
            [1, 1, 1, 1, 1, 1],  # all active
        ],
        dtype=torch.bool,
    )

    assert torch.allclose(indicator_func(X), expected_mask)


@pytest.mark.parametrize(
    ["kernel_features", "expected_active_dims"],
    [
        [[], [0, 1, 2, 3, 4, 5, 6, 7, 8]],
        [["f1", "f2", "f3", "f4"], [0, 1, 2, 3, 6, 7, 8]],
        [["f2", "f4"], [1, 3, 7]],
    ],
)
def test_compute_base_kernel_active_dims(kernel_features, expected_active_dims):
    feats = ["f1", "f2", "f3", "f4", "indicator1", "indicator2"]
    conditions = [
        ("f1", "indicator1", ThresholdCondition(threshold=1.0, operator=">")),
        ("f2", "indicator2", SelectionCondition(selection=[5, 10])),
        ("f3", "f3", NonZeroCondition()),
    ]

    active_dims = list(range(len(feats)))

    # conditions are required to determine which dimensions have an embedding appended
    data_model = WedgeKernel(
        base_kernel=LinearKernel(features=kernel_features), conditions=conditions
    )

    base_kernel_active_dims = compute_base_kernel_active_dims(
        data_model,
        active_dims,
        _get_features_to_idx_mapper(feats),
    )

    assert expected_active_dims == base_kernel_active_dims


def test_compute_base_kernel_active_dims_subset():
    # the kernel only sees f1, f2 and the indicator, so indices are relative to them
    feats = ["task", "f1", "f2", "indicator"]
    conditions = [("f2", "indicator", ThresholdCondition(threshold=0.0, operator=">"))]
    data_model = WedgeKernel(
        base_kernel=LinearKernel(features=["f1", "f2"]), conditions=conditions
    )

    base_kernel_active_dims = compute_base_kernel_active_dims(
        data_model, [1, 2, 3], _get_features_to_idx_mapper(feats)
    )

    assert base_kernel_active_dims == [0, 1, 4]


def test_build_indicator_func_subset():
    feats = ["task", "f1", "indicator"]
    conditions = [("f1", "indicator", ThresholdCondition(threshold=1.0, operator=">"))]

    indicator_func = build_indicator_func(
        conditions, [1, 2], _get_features_to_idx_mapper(feats)
    )

    X = torch.tensor([[0.5, 0.0], [0.5, 1.5]])
    expected_mask = torch.tensor([[0, 1], [1, 1]], dtype=torch.bool)
    assert torch.equal(indicator_func(X), expected_mask)


@pytest.mark.parametrize(
    "active_dims",
    [
        [0, 1],  # the indicator lies outside
        [0, 2],  # the conditional feature lies outside
    ],
)
def test_build_indicator_func_outside_active_dims(active_dims):
    feats = ["f1", "f2", "indicator"]
    conditions = [("f2", "indicator", ThresholdCondition(threshold=0.0, operator=">"))]

    with pytest.raises(ValueError, match="active dimensions"):
        build_indicator_func(
            conditions, active_dims, _get_features_to_idx_mapper(feats)
        )


def test_compute_base_kernel_active_dims_outside_active_dims():
    feats = ["f1", "f2", "indicator"]
    conditions = [("f2", "indicator", ThresholdCondition(threshold=0.0, operator=">"))]
    data_model = WedgeKernel(base_kernel=LinearKernel(), conditions=conditions)

    with pytest.raises(ValueError, match="active dimensions"):
        compute_base_kernel_active_dims(
            data_model, [0, 2], _get_features_to_idx_mapper(feats)
        )


def test_compute_base_kernel_active_dims_invalid():
    feats = ["f1", "f2", "f3", "f4", "indicator1", "indicator2"]
    conditions = [
        ("f1", "indicator1", ThresholdCondition(threshold=1.0, operator=">")),
        ("f2", "indicator2", SelectionCondition(selection=[5, 10])),
        ("f3", "f3", NonZeroCondition()),
    ]

    active_dims = list(range(len(feats)))

    data_model = WedgeKernel(base_kernel=LinearKernel(), conditions=conditions)

    with pytest.raises(ValueError, match="active_dims"):
        compute_base_kernel_active_dims(
            data_model,
            [],
            _get_features_to_idx_mapper(feats),
        )

    with pytest.raises(ValueError, match="features_to_idx_mapper"):
        compute_base_kernel_active_dims(
            data_model,
            active_dims,
            None,
        )
