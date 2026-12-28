from typing import Optional, Tuple

import torch
from gpytorch.kernels.kernel import Kernel
from torch import Tensor


_AUTO_CHUNK_THRESHOLD = 128
_AUTO_CHUNK_SIZE = 32
_ORDER2_SQRT_EPS = 1e-12


def _expand_values_like(X: Tensor, values: Tensor) -> Tensor:
    shape = X.shape
    values_reshaped = values.view(*([1] * (len(shape) - 1)), -1)
    return values_reshaped.expand(*shape[:-1], -1).to(X)


def _prepend_values(X: Tensor, values: Tensor) -> Tensor:
    return torch.cat([_expand_values_like(X, values), X], dim=-1)


def _append_values(X: Tensor, values: Tensor) -> Tensor:
    return torch.cat([X, _expand_values_like(X, values)], dim=-1)


def _interpolate(x: Tensor, y: Tensor, x_new: Tensor) -> Tensor:
    """Evaluate the piecewise linear curves (x, y) at x_new, along the last axis.

    Unlike a `torch.jit.script`-ed `interp1d` under `vmap`, plain tensor operations
    give correct gradients whether or not the first call in a process needs them.
    """
    right = torch.searchsorted(x.detach().contiguous(), x_new.detach(), right=True)
    left = (right - 1).clamp(0, x.shape[-1] - 2)
    x0, x1 = x.gather(-1, left), x.gather(-1, left + 1)
    y0, y1 = y.gather(-1, left), y.gather(-1, left + 1)
    # Tied knots have no slope; the clamp keeps values and gradients finite.
    return y0 + (x_new - x0) * (y1 - y0) / (x1 - x0).clamp_min(1e-8)


def _prepare_piecewise_linear_xy(
    X: Tensor,
    idx_x: Tensor,
    idx_y: Tensor,
    prepend_x: Tensor,
    prepend_y: Tensor,
    append_x: Tensor,
    append_y: Tensor,
    normalize_y: Tensor,
    normalize_x: bool = True,
) -> Tuple[Tensor, Tensor]:
    x = X[..., idx_x]
    y = X[..., idx_y]

    if prepend_x.numel() > 0:
        x = _prepend_values(x, prepend_x)
    if append_x.numel() > 0:
        x = _append_values(x, append_x)

    if normalize_x:
        x_max = x.max(dim=-1, keepdim=True).values
        x = x / torch.clamp(x_max, min=1e-8)

    if prepend_y.numel() > 0:
        y = _prepend_values(y, prepend_y)
    if append_y.numel() > 0:
        y = _append_values(y, append_y)

    if normalize_y.numel() == 1:
        y = y / normalize_y

    return x, y


def _integrate_piecewise_diff(d0: Tensor, d1: Tensor, dx: Tensor, order: int) -> Tensor:
    if order == 1:
        abs0 = torch.abs(d0)
        abs1 = torch.abs(d1)
        same_sign = (d0 * d1) >= 0
        sum_abs = abs0 + abs1
        denom = torch.clamp(sum_abs, min=1e-12)

        area_same = 0.5 * sum_abs * dx
        sq_sum = (abs0 * abs0) + (abs1 * abs1)
        area_cross = 0.5 * dx * sq_sum / denom
        area = torch.where(same_sign, area_same, area_cross)
        return area.sum(dim=-1)
    if order == 2:
        area = (dx / 3.0) * ((d0 * d0) + (d0 * d1) + (d1 * d1))
        return torch.sqrt(torch.clamp(area.sum(dim=-1), min=_ORDER2_SQRT_EPS))
    raise ValueError("order must be 1 or 2.")


def _piecewise_linear_wasserstein(
    x1: Tensor,
    y1: Tensor,
    x2: Tensor,
    y2: Tensor,
    order: int = 1,
) -> Tensor:
    """Exact distance between paired curves; leading axes broadcast.

    The difference of two curves is linear between their merged knots, so the knots
    of the pair suffice, however many other curves are in the batch. They stay
    attached to the graph, which gradients with respect to knot positions need.
    """
    shape = torch.broadcast_shapes(x1.shape[:-1], x2.shape[:-1])
    x1, y1 = x1.expand(*shape, -1), y1.expand(*shape, -1)
    x2, y2 = x2.expand(*shape, -1), y2.expand(*shape, -1)
    grid = torch.sort(torch.cat([x1, x2], dim=-1), dim=-1).values
    diff = _interpolate(x1, y1, grid) - _interpolate(x2, y2, grid)
    return _integrate_piecewise_diff(
        diff[..., :-1], diff[..., 1:], grid.diff(dim=-1), order=order
    )


def _pairwise_piecewise_linear_wasserstein(
    x1: Tensor,
    y1: Tensor,
    x2: Tensor,
    y2: Tensor,
    pair_chunk_size: Optional[int] = None,
    order: int = 1,
) -> Tensor:
    """Distances (..., n1, n2) between all curves of two sets, in chunks over n2."""
    if pair_chunk_size is not None and pair_chunk_size < 1:
        raise ValueError("pair_chunk_size must be None or >= 1.")
    n2 = x2.shape[-2]
    if pair_chunk_size is None:
        pair_chunk_size = _AUTO_CHUNK_SIZE if n2 >= _AUTO_CHUNK_THRESHOLD else n2
    x1, y1 = x1.unsqueeze(-2), y1.unsqueeze(-2)
    x2, y2 = x2.unsqueeze(-3), y2.unsqueeze(-3)
    chunks = [
        _piecewise_linear_wasserstein(x1, y1, x2_chunk, y2_chunk, order=order)
        for x2_chunk, y2_chunk in zip(
            x2.split(pair_chunk_size, dim=-2), y2.split(pair_chunk_size, dim=-2)
        )
    ]
    return torch.cat(chunks, dim=-1)


class WassersteinKernel(Kernel):
    has_lengthscale = True

    def __init__(self, squared: bool = False, **kwargs):
        if kwargs.pop("ard_num_dims", None) not in (None, 1):
            raise ValueError("Shape kernels support only one scalar lengthscale.")
        super(WassersteinKernel, self).__init__(**kwargs)
        self.squared = squared

    def calc_wasserstein_distances(self, x1: Tensor, x2: Tensor):
        return (torch.cdist(x1, x2, p=1) / x1.shape[-1]).clamp_min(1e-15)

    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        diag: bool = False,
        last_dim_is_batch: bool = False,
    ) -> Tensor:
        x1_scaled = x1 / self.lengthscale
        x2_scaled = x2 / self.lengthscale

        if diag:
            if x1_scaled.shape == x2_scaled.shape:
                dists = (x1_scaled - x2_scaled).abs().mean(dim=-1).clamp_min(1e-15)
            else:
                dists = self.calc_wasserstein_distances(x1_scaled, x2_scaled).diagonal(
                    dim1=-2,
                    dim2=-1,
                )
        else:
            dists = self.calc_wasserstein_distances(x1_scaled, x2_scaled)

        if self.squared:
            return torch.exp(-(dists**2))
        return torch.exp(-dists)


class ExactWassersteinKernel(Kernel):
    has_lengthscale = True

    def __init__(
        self,
        squared: bool = False,
        idx_x: Optional[Tensor] = None,
        idx_y: Optional[Tensor] = None,
        prepend_x: Optional[Tensor] = None,
        prepend_y: Optional[Tensor] = None,
        append_x: Optional[Tensor] = None,
        append_y: Optional[Tensor] = None,
        normalize_y: Optional[Tensor] = None,
        normalize_x: bool = True,
        pair_chunk_size: Optional[int] = None,
        order: int = 1,
        **kwargs,
    ):
        if kwargs.pop("ard_num_dims", None) not in (None, 1):
            raise ValueError("Shape kernels support only one scalar lengthscale.")
        super(ExactWassersteinKernel, self).__init__(**kwargs)
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2.")
        self.squared = squared
        self.register_buffer("idx_x", idx_x)
        self.register_buffer("idx_y", idx_y)
        self.register_buffer("prepend_x", prepend_x)
        self.register_buffer("prepend_y", prepend_y)
        self.register_buffer("append_x", append_x)
        self.register_buffer("append_y", append_y)
        self.register_buffer("normalize_y", normalize_y)
        self.normalize_x = normalize_x
        self.pair_chunk_size = pair_chunk_size
        self.order = order

    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        diag: bool = False,
        last_dim_is_batch: bool = False,
    ) -> Tensor:
        if self.idx_x is None or self.idx_y is None:
            raise RuntimeError("ExactWassersteinKernel is missing x/y index settings.")
        if (
            self.prepend_x is None
            or self.prepend_y is None
            or self.append_x is None
            or self.append_y is None
            or self.normalize_y is None
        ):
            raise RuntimeError(
                "ExactWassersteinKernel is missing prepend/append/normalize settings."
            )

        x1_x, x1_y = _prepare_piecewise_linear_xy(
            x1,
            self.idx_x,
            self.idx_y,
            self.prepend_x,
            self.prepend_y,
            self.append_x,
            self.append_y,
            self.normalize_y,
            normalize_x=self.normalize_x,
        )
        x2_x, x2_y = _prepare_piecewise_linear_xy(
            x2,
            self.idx_x,
            self.idx_y,
            self.prepend_x,
            self.prepend_y,
            self.append_x,
            self.append_y,
            self.normalize_y,
            normalize_x=self.normalize_x,
        )
        if diag and x1_x.shape[-2] == x2_x.shape[-2]:
            dists = _piecewise_linear_wasserstein(
                x1_x, x1_y, x2_x, x2_y, order=self.order
            )
        else:
            dists = _pairwise_piecewise_linear_wasserstein(
                x1_x,
                x1_y,
                x2_x,
                x2_y,
                pair_chunk_size=self.pair_chunk_size,
                order=self.order,
            )
            if diag:
                dists = dists.diagonal(dim1=-2, dim2=-1)

        lengthscale = self.lengthscale.squeeze(-1) if diag else self.lengthscale
        dists = dists / lengthscale

        dists = dists.clamp_min(1e-15)

        if self.squared:
            return torch.exp(-(dists**2))
        return torch.exp(-dists)
