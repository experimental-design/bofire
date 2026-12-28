import pytest
import torch
from torch.testing import assert_close

from bofire.kernels.shape import (
    ExactWassersteinKernel,
    WassersteinKernel,
    _pairwise_piecewise_linear_wasserstein,
)
from bofire.utils.torch_tools import interp1d


@pytest.mark.parametrize("kernel_cls", [WassersteinKernel, ExactWassersteinKernel])
def test_shape_kernel_rejects_ard(kernel_cls):
    with pytest.raises(ValueError, match="only one scalar lengthscale"):
        kernel_cls(ard_num_dims=4)


def _make_monotonic_x(
    batch: int,
    n: int,
    points: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    raw = torch.rand(batch, n, points, dtype=dtype)
    return torch.sort(raw, dim=-1).values


def test_pairwise_piecewise_linear_wasserstein_chunked_matches_baseline():
    dtype = torch.double
    batch, n1, n2, points = 2, 3, 4, 8

    x1 = _make_monotonic_x(batch, n1, points, dtype=dtype)
    x2 = _make_monotonic_x(batch, n2, points, dtype=dtype)
    y1 = torch.rand(batch, n1, points, dtype=dtype, requires_grad=True)
    y2 = torch.rand(batch, n2, points, dtype=dtype, requires_grad=True)

    baseline = _pairwise_piecewise_linear_wasserstein(
        x1,
        y1,
        x2,
        y2,
        pair_chunk_size=None,
    )
    baseline.sum().backward()
    y1_grad_baseline = y1.grad.detach().clone()
    y2_grad_baseline = y2.grad.detach().clone()

    y1.grad.zero_()
    y2.grad.zero_()

    chunked = _pairwise_piecewise_linear_wasserstein(
        x1,
        y1,
        x2,
        y2,
        pair_chunk_size=2,
    )
    chunked.sum().backward()

    assert_close(chunked, baseline, rtol=1e-8, atol=1e-10)
    assert_close(y1.grad, y1_grad_baseline, rtol=1e-7, atol=1e-9)
    assert_close(y2.grad, y2_grad_baseline, rtol=1e-7, atol=1e-9)


def test_pairwise_piecewise_linear_wasserstein_auto_chunk_matches_explicit():
    dtype = torch.double
    batch, n1, n2, points = 1, 2, 130, 7

    x1 = _make_monotonic_x(batch, n1, points, dtype=dtype)
    x2 = _make_monotonic_x(batch, n2, points, dtype=dtype)
    y1 = torch.rand(batch, n1, points, dtype=dtype, requires_grad=True)
    y2 = torch.rand(batch, n2, points, dtype=dtype, requires_grad=True)

    auto = _pairwise_piecewise_linear_wasserstein(
        x1,
        y1,
        x2,
        y2,
        pair_chunk_size=None,
    )
    auto.sum().backward()
    y1_grad_auto = y1.grad.detach().clone()
    y2_grad_auto = y2.grad.detach().clone()

    y1.grad.zero_()
    y2.grad.zero_()

    explicit = _pairwise_piecewise_linear_wasserstein(
        x1,
        y1,
        x2,
        y2,
        pair_chunk_size=32,
    )
    explicit.sum().backward()

    assert_close(auto, explicit, rtol=1e-8, atol=1e-10)
    assert_close(y1.grad, y1_grad_auto, rtol=1e-7, atol=1e-9)
    assert_close(y2.grad, y2_grad_auto, rtol=1e-7, atol=1e-9)


def test_pairwise_piecewise_linear_wasserstein_order2_matches_manual():
    dtype = torch.double
    x1 = _make_monotonic_x(batch=1, n=1, points=6, dtype=dtype)
    x2 = _make_monotonic_x(batch=1, n=1, points=5, dtype=dtype)
    y1 = torch.rand(1, 1, 6, dtype=dtype)
    y2 = torch.rand(1, 1, 5, dtype=dtype)
    union_x = torch.unique(torch.cat([x1.reshape(-1), x2.reshape(-1)]))

    d = _pairwise_piecewise_linear_wasserstein(
        x1,
        y1,
        x2,
        y2,
        pair_chunk_size=None,
        order=2,
    )

    y1_u = interp1d(x1[0, 0], y1[0, 0], union_x)
    y2_u = interp1d(x2[0, 0], y2[0, 0], union_x)
    diff = y1_u - y2_u
    d0 = diff[:-1]
    d1 = diff[1:]
    dx = union_x[1:] - union_x[:-1]
    expected = torch.sqrt(
        torch.clamp(((dx / 3.0) * ((d0 * d0) + (d0 * d1) + (d1 * d1))).sum(), min=0.0)
    )

    assert_close(d.squeeze(), expected, rtol=1e-10, atol=1e-12)


def test_exact_wasserstein_kernel_chunked_matches_baseline():
    dtype = torch.double
    batch, n1, n2, points = 2, 3, 4, 7
    idx_y = torch.arange(points, dtype=torch.long)
    idx_x = torch.arange(points, 2 * points, dtype=torch.long)

    x1_x = _make_monotonic_x(batch, n1, points, dtype=dtype)
    x2_x = _make_monotonic_x(batch, n2, points, dtype=dtype)
    x1_y = torch.rand(batch, n1, points, dtype=dtype)
    x2_y = torch.rand(batch, n2, points, dtype=dtype)

    x1 = torch.cat([x1_y, x1_x], dim=-1).requires_grad_(True)
    x2 = torch.cat([x2_y, x2_x], dim=-1).requires_grad_(True)

    kwargs = {
        "idx_x": idx_x,
        "idx_y": idx_y,
        "prepend_x": torch.tensor([], dtype=dtype),
        "prepend_y": torch.tensor([], dtype=dtype),
        "append_x": torch.tensor([], dtype=dtype),
        "append_y": torch.tensor([], dtype=dtype),
        "normalize_y": torch.tensor([1.0], dtype=dtype),
        "normalize_x": True,
    }
    kernel_baseline = ExactWassersteinKernel(**kwargs, pair_chunk_size=None)
    kernel_chunked = ExactWassersteinKernel(**kwargs, pair_chunk_size=2)
    kernel_chunked.raw_lengthscale.data.copy_(kernel_baseline.raw_lengthscale.data)

    out_baseline = kernel_baseline.forward(x1, x2)
    out_baseline.sum().backward()
    x1_grad_baseline = x1.grad.detach().clone()
    x2_grad_baseline = x2.grad.detach().clone()

    x1.grad.zero_()
    x2.grad.zero_()

    out_chunked = kernel_chunked.forward(x1, x2)
    out_chunked.sum().backward()

    assert_close(out_chunked, out_baseline, rtol=1e-8, atol=1e-10)
    assert_close(x1.grad, x1_grad_baseline, rtol=1e-6, atol=1e-8)
    assert_close(x2.grad, x2_grad_baseline, rtol=1e-6, atol=1e-8)


def test_wasserstein_kernel_diag_matches_matrix_diagonal():
    dtype = torch.double
    x1 = torch.rand(6, 9, dtype=dtype)
    x2 = torch.rand(6, 9, dtype=dtype)
    kernel = WassersteinKernel()

    full = kernel.forward(x1, x2, diag=False)
    diag = kernel.forward(x1, x2, diag=True)

    assert_close(diag, full.diagonal(dim1=-2, dim2=-1), rtol=1e-8, atol=1e-10)


def test_exact_wasserstein_kernel_diag_matches_matrix_diagonal():
    dtype = torch.double
    batch, n, points = 2, 4, 7
    idx_y = torch.arange(points, dtype=torch.long)
    idx_x = torch.arange(points, 2 * points, dtype=torch.long)

    x1_x = _make_monotonic_x(batch, n, points, dtype=dtype)
    x2_x = _make_monotonic_x(batch, n, points, dtype=dtype)
    x1_y = torch.rand(batch, n, points, dtype=dtype)
    x2_y = torch.rand(batch, n, points, dtype=dtype)
    x1 = torch.cat([x1_y, x1_x], dim=-1)
    x2 = torch.cat([x2_y, x2_x], dim=-1)

    kernel = ExactWassersteinKernel(
        idx_x=idx_x,
        idx_y=idx_y,
        prepend_x=torch.tensor([], dtype=dtype),
        prepend_y=torch.tensor([], dtype=dtype),
        append_x=torch.tensor([], dtype=dtype),
        append_y=torch.tensor([], dtype=dtype),
        normalize_y=torch.tensor([1.0], dtype=dtype),
        normalize_x=True,
    )

    full = kernel.forward(x1, x2, diag=False)
    diag = kernel.forward(x1, x2, diag=True)

    assert_close(diag, full.diagonal(dim1=-2, dim2=-1), rtol=1e-8, atol=1e-10)


def test_exact_wasserstein_kernel_order2_chunked_matches_baseline():
    dtype = torch.double
    batch, n1, n2, points = 1, 3, 130, 7
    idx_y = torch.arange(points, dtype=torch.long)
    idx_x = torch.arange(points, 2 * points, dtype=torch.long)

    x1_x = _make_monotonic_x(batch, n1, points, dtype=dtype)
    x2_x = _make_monotonic_x(batch, n2, points, dtype=dtype)
    x1_y = torch.rand(batch, n1, points, dtype=dtype)
    x2_y = torch.rand(batch, n2, points, dtype=dtype)
    x1 = torch.cat([x1_y, x1_x], dim=-1).requires_grad_(True)
    x2 = torch.cat([x2_y, x2_x], dim=-1).requires_grad_(True)

    kwargs = {
        "idx_x": idx_x,
        "idx_y": idx_y,
        "prepend_x": torch.tensor([], dtype=dtype),
        "prepend_y": torch.tensor([], dtype=dtype),
        "append_x": torch.tensor([], dtype=dtype),
        "append_y": torch.tensor([], dtype=dtype),
        "normalize_y": torch.tensor([1.0], dtype=dtype),
        "normalize_x": True,
        "order": 2,
    }
    kernel_auto = ExactWassersteinKernel(**kwargs, pair_chunk_size=None)
    kernel_explicit = ExactWassersteinKernel(**kwargs, pair_chunk_size=32)
    kernel_explicit.raw_lengthscale.data.copy_(kernel_auto.raw_lengthscale.data)

    out_auto = kernel_auto.forward(x1, x2)
    out_auto.sum().backward()
    x1_grad_auto = x1.grad.detach().clone()
    x2_grad_auto = x2.grad.detach().clone()

    x1.grad.zero_()
    x2.grad.zero_()

    out_explicit = kernel_explicit.forward(x1, x2)
    out_explicit.sum().backward()

    assert_close(out_auto, out_explicit, rtol=1e-8, atol=1e-10)
    assert_close(x1.grad, x1_grad_auto, rtol=1e-6, atol=1e-8)
    assert_close(x2.grad, x2_grad_auto, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("order", [1, 2])
def test_pairwise_wasserstein_matches_numerical_integral(order):
    torch.manual_seed(0)
    dtype = torch.double
    x1, x2 = (_make_monotonic_x(2, n, 5, dtype) for n in (3, 4))
    for x in (x1, x2):  # curves on a common range, tied at both ends
        x[..., 0], x[..., -1] = 0.0, 1.0
    y1, y2 = torch.rand(2, 3, 5, dtype=dtype), torch.rand(2, 4, 5, dtype=dtype)

    d = _pairwise_piecewise_linear_wasserstein(x1, y1, x2, y2, order=order)

    grid = torch.linspace(0, 1, 20001, dtype=dtype)
    for b, i, j in [(0, 0, 0), (0, 2, 3), (1, 1, 2)]:
        diff = interp1d(x1[b, i], y1[b, i], grid) - interp1d(x2[b, j], y2[b, j], grid)
        expected = torch.trapezoid(diff.abs() ** order, grid) ** (1 / order)
        assert_close(d[b, i, j], expected, rtol=1e-6, atol=1e-7)


def test_exact_wasserstein_kernel_pair_is_independent_of_batch():
    dtype = torch.double
    empty = torch.tensor([], dtype=dtype)
    kernel = ExactWassersteinKernel(
        idx_x=torch.arange(3),
        idx_y=torch.arange(3, 6),
        prepend_x=empty,
        prepend_y=empty,
        append_x=empty,
        append_y=empty,
        normalize_y=torch.tensor([1.0], dtype=dtype),
        normalize_x=False,
    )
    a = torch.tensor([[0.0, 0.5, 1.0, 0.0, 0.5, 0.2]], dtype=dtype)
    b = torch.tensor([[0.0, 0.5, 1.0, 0.3, 0.6, 0.6]], dtype=dtype)
    longer = torch.tensor([[0.0, 2.5, 5.0, 0.0, 0.5, 0.2]], dtype=dtype)

    alone = kernel.forward(a, b)
    in_batch = kernel.forward(a, torch.cat([b, longer]))

    assert_close(in_batch[:, :1], alone, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_exact_wasserstein_kernel_knot_gradients_match_finite_differences(order):
    torch.manual_seed(0)
    dtype = torch.double
    n_train, points = 6, 3
    # Columns 0-2 are interior knot positions, columns 3-5 their heights. The
    # fixed endpoints are shared by every curve, so the merged knots have ties.
    kernel = ExactWassersteinKernel(
        idx_x=torch.arange(points),
        idx_y=torch.arange(points, 2 * points),
        prepend_x=torch.tensor([0.0], dtype=dtype),
        prepend_y=torch.tensor([0.0], dtype=dtype),
        append_x=torch.tensor([1.0], dtype=dtype),
        append_y=torch.tensor([1.0], dtype=dtype),
        normalize_y=torch.tensor([1.0], dtype=dtype),
        order=order,
    )
    kernel.lengthscale = 0.3

    def make(n):
        knots = 0.1 + 0.8 * torch.sort(torch.rand(n, points, dtype=dtype), -1).values
        return torch.cat([knots, torch.rand(n, points, dtype=dtype)], dim=-1)

    X_train, x = make(n_train), make(1)

    def f(x):
        return kernel.forward(x, X_train).sum()

    x_grad = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(f(x_grad), x_grad)
    eps = 1e-6
    fd = torch.stack(
        [
            (f(x + eps * e) - f(x - eps * e)) / (2 * eps)
            for e in torch.eye(2 * points, dtype=dtype)
        ]
    )
    assert_close(grad[0], fd, rtol=1e-5, atol=1e-8)

    # Identical curves give zero-width grid segments; gradients stay finite.
    X = torch.cat([X_train, X_train[:1]]).requires_grad_(True)
    (grad_self,) = torch.autograd.grad(kernel.forward(X, X).sum(), X)
    assert torch.isfinite(grad_self).all()
