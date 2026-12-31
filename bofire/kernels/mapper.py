from typing import Callable, Dict, List, Optional, Tuple, Type

import gpytorch
import torch
from botorch.models.kernels.categorical import CategoricalKernel
from botorch.models.kernels.downsampling import DownsamplingKernel
from botorch.models.kernels.infinite_width_bnn import InfiniteWidthBNNKernel
from botorch.models.kernels.positive_index import PositiveIndexKernel
from botorch.models.map_saas import get_additive_map_saas_covar_module
from botorch.models.transforms.input import (
    ChainedInputTransform,
    FilterFeatures,
    InputTransform,
)
from gpytorch.kernels import IndexKernel
from gpytorch.kernels import Kernel as GpytorchKernel

import bofire.data_models.kernels.api as data_models
import bofire.priors.api as priors
from bofire.data_models.domain.api import Inputs
from bofire.data_models.encodings.api import DescriptorEncoding
from bofire.data_models.features.api import CategoricalInput, ContinuousInput
from bofire.data_models.priors.api import Positive
from bofire.data_models.types import InputTransformSpecs
from bofire.kernels.aggregation import PolynomialFeatureInteractionKernel
from bofire.kernels.conditional import (
    WedgeKernel,
    build_indicator_func,
    compute_base_kernel_active_dims,
)
from bofire.kernels.fingerprint_kernels.base_fingerprint_kernel import (
    batch_tanimoto_sim,
)
from bofire.kernels.fingerprint_kernels.tanimoto_kernel import TanimotoKernel
from bofire.kernels.shape import ExactWassersteinKernel, WassersteinKernel
from bofire.kernels.spherical_kernels import SphericalLinearKernel
from bofire.utils.torch_tools import tkwargs


def register(
    data_model_cls: Type[data_models.Kernel],
    map_fn: Optional[Callable] = None,
):
    """Register a custom kernel mapping from data model to factory function.

    Can be used as a decorator or as a direct function call::

        # Decorator form
        @register(MyKernelDataModel)
        def map_my_kernel(
            data_model, batch_shape, active_dims, features_to_idx_mapper, **kwargs
        ):
            return MyGpytorchKernel(...)

        # Direct call form
        register(MyKernelDataModel, map_my_kernel)

    Args:
        data_model_cls: The Pydantic data model class.
        map_fn: A callable that takes ``(data_model, batch_shape, active_dims,
            features_to_idx_mapper, **kwargs)`` and returns a gpytorch kernel. It
            must accept further keyword arguments, such as ``inputs``, and pass
            them on to the kernels it maps itself. If not provided, returns a
            decorator.

    Returns:
        The mapping function (unchanged) when used as a decorator, None otherwise.
    """

    def _register(fn: Callable) -> Callable:
        # Register with the data model union first so a discriminator conflict
        # is raised before the functional map is touched (no partial state).
        data_models.register_kernel(data_model_cls)
        KERNEL_MAP[data_model_cls] = fn

        return fn

    if map_fn is not None:
        _register(map_fn)
        return None

    return _register


def _compute_active_dims(
    data_model: data_models.FeatureSpecificKernel,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
) -> List[int]:
    if data_model.features:
        if features_to_idx_mapper is None:
            raise RuntimeError(
                "features_to_idx_mapper must be defined when using only a subset of features"
            )
        active_dims = features_to_idx_mapper(data_model.features)
    return active_dims


def _lengthscale(data_model, d: int) -> dict:
    """The lengthscale prior and constraint of a kernel over `d` dimensions, as
    gpytorch keyword arguments; without a constraint, the lengthscale is positive."""
    prior = (
        priors.map(data_model.lengthscale_prior, d=d)
        if data_model.lengthscale_prior is not None
        else None
    )
    return {
        "lengthscale_prior": prior,
        "lengthscale_constraint": priors.map_constraint(
            data_model.lengthscale_constraint or Positive(), prior=prior
        ),
    }


def map_RBFKernel(
    data_model: data_models.RBFKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.RBFKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return gpytorch.kernels.RBFKernel(
        batch_shape=batch_shape,
        ard_num_dims=len(active_dims) if data_model.ard else None,
        active_dims=active_dims,
        **_lengthscale(data_model, d=len(active_dims)),
    )


def map_MaternKernel(
    data_model: data_models.MaternKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.MaternKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return gpytorch.kernels.MaternKernel(
        batch_shape=batch_shape,
        ard_num_dims=len(active_dims) if data_model.ard else None,
        active_dims=active_dims,
        nu=data_model.nu,
        **_lengthscale(data_model, d=len(active_dims)),
    )


def map_AdditiveMapSaasKernel(
    data_model: data_models.AdditiveMapSaasKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.AdditiveKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return get_additive_map_saas_covar_module(
        ard_num_dims=len(active_dims),
        num_taus=data_model.n_taus,
        active_dims=tuple(active_dims),
        batch_shape=batch_shape,
        # its priors hold tensors, which are not moved by a later `.to()`
        **tkwargs,
    )


def map_InfiniteWidthBNNKernel(
    data_model: data_models.InfiniteWidthBNNKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> InfiniteWidthBNNKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return InfiniteWidthBNNKernel(
        batch_shape=batch_shape,
        active_dims=tuple(active_dims),
        depth=data_model.depth,
    )


def map_LinearKernel(
    data_model: data_models.LinearKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.LinearKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    variance_prior = (
        priors.map(data_model.variance_prior, d=len(active_dims))
        if data_model.variance_prior is not None
        else None
    )
    return gpytorch.kernels.LinearKernel(
        batch_shape=batch_shape,
        active_dims=active_dims,
        variance_prior=variance_prior,
        variance_constraint=priors.map_constraint(Positive(), prior=variance_prior),
    )


def map_PolynomialKernel(
    data_model: data_models.PolynomialKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.PolynomialKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    offset_prior = (
        priors.map(data_model.offset_prior, d=len(active_dims))
        if data_model.offset_prior is not None
        else None
    )
    return gpytorch.kernels.PolynomialKernel(
        batch_shape=batch_shape,
        active_dims=active_dims,
        power=data_model.power,
        offset_prior=offset_prior,
        offset_constraint=priors.map_constraint(Positive(), prior=offset_prior),
    )


def map_AdditiveKernel(
    data_model: data_models.AdditiveKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.AdditiveKernel:
    return gpytorch.kernels.AdditiveKernel(
        *[
            map(
                data_model=k,
                batch_shape=batch_shape,
                active_dims=active_dims,
                features_to_idx_mapper=features_to_idx_mapper,
                **kwargs,
            )
            for k in data_model.kernels
        ],
    )


def map_MultiplicativeKernel(
    data_model: data_models.MultiplicativeKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.ProductKernel:
    return gpytorch.kernels.ProductKernel(
        *[
            map(
                data_model=k,
                batch_shape=batch_shape,
                active_dims=active_dims,
                features_to_idx_mapper=features_to_idx_mapper,
                **kwargs,
            )
            for k in data_model.kernels
        ],
    )


def map_ScaleKernel(
    data_model: data_models.ScaleKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> gpytorch.kernels.ScaleKernel:
    outputscale_prior = (
        priors.map(data_model.outputscale_prior, d=len(active_dims))
        if data_model.outputscale_prior is not None
        else None
    )
    return gpytorch.kernels.ScaleKernel(
        base_kernel=map(
            data_model.base_kernel,
            batch_shape=batch_shape,
            active_dims=active_dims,
            features_to_idx_mapper=features_to_idx_mapper,
            **kwargs,
        ),
        outputscale_prior=outputscale_prior,
        outputscale_constraint=(
            priors.map_constraint(
                data_model.outputscale_constraint or Positive(),
                prior=outputscale_prior,
            )
        ),
    )


def map_TanimotoKernel(
    data_model: data_models.TanimotoKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    inputs: Optional[Inputs] = None,
    **kwargs,
) -> TanimotoKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    if data_model.fingerprints is None:
        return TanimotoKernel(batch_shape=batch_shape, active_dims=active_dims)
    if len(active_dims) != 1:
        raise ValueError(
            "A Tanimoto kernel with fingerprints needs its input encoded as ordinal "
            f"codes, but {data_model.features} is encoded into {len(active_dims)} "
            "columns."
        )
    # one feature by the kernel's validator; inputs are passed by the single-task GP
    assert data_model.features is not None and inputs is not None
    feature = inputs.get_by_key(data_model.features[0])
    data_model.fingerprints.validate_for_feature(feature)
    return TanimotoKernel(
        batch_shape=batch_shape,
        active_dims=active_dims,
        tanimoto_similarity_matrix=_similarities(data_model.fingerprints, feature),
    )


# Tanimoto similarities between all categories of an input, by fingerprint settings
# and descriptor data (in category order); computed once per process
_SIMILARITIES: Dict[Tuple[str, str], torch.Tensor] = {}


def _similarities(
    fingerprints: DescriptorEncoding, feature: CategoricalInput
) -> torch.Tensor:
    assert feature.descriptors is not None  # checked by validate_for_feature
    key = (fingerprints.model_dump_json(), feature.descriptors.model_dump_json())
    if key not in _SIMILARITIES:
        bits = torch.tensor(fingerprints.table(feature).to_numpy(), **tkwargs)
        _SIMILARITIES[key] = batch_tanimoto_sim(bits, bits).clamp_min(0)
    return _SIMILARITIES[key]


def map_HammingDistanceKernel(
    data_model: data_models.HammingDistanceKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> GpytorchKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return CategoricalKernel(
        batch_shape=batch_shape,
        ard_num_dims=len(active_dims) if data_model.ard else None,
        active_dims=active_dims,
        **_lengthscale(data_model, d=len(active_dims)),
    )


def map_IndexKernel(
    data_model: data_models.IndexKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> GpytorchKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return IndexKernel(
        batch_shape=batch_shape,
        num_tasks=data_model.num_categories,
        rank=data_model.rank,
        active_dims=active_dims,
        prior=(
            priors.map(data_model.prior, d=len(active_dims))
            if data_model.prior is not None
            else None
        ),
        var_constraint=priors.map_constraint(data_model.var_constraint or Positive()),
    )


def map_PositiveIndexKernel(
    data_model: data_models.PositiveIndexKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> GpytorchKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return PositiveIndexKernel(
        batch_shape=batch_shape,
        num_tasks=data_model.num_categories,
        rank=data_model.rank,
        active_dims=active_dims,
        task_prior=(
            priors.map(data_model.task_prior, d=len(active_dims))
            if data_model.task_prior is not None
            else None
        ),
        diag_prior=(
            priors.map(data_model.diag_prior, d=len(active_dims))
            if data_model.diag_prior is not None
            else None
        ),
        normalize_covar_matrix=data_model.normalize_covar_matrix,
        var_constraint=priors.map_constraint(data_model.var_constraint or Positive()),
        target_task_index=data_model.target_task_index,
        unit_scale_for_target=data_model.unit_scale_for_target,
    )


def map_WassersteinKernel(
    data_model: data_models.WassersteinKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> WassersteinKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    return WassersteinKernel(
        squared=data_model.squared,
        **_lengthscale(data_model, d=len(active_dims)),
        active_dims=active_dims,
    )


def map_ExactWassersteinKernel(
    data_model: data_models.ExactWassersteinKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> ExactWassersteinKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    idx_x = torch.as_tensor(data_model.idx_x, dtype=torch.long)
    idx_y = torch.as_tensor(data_model.idx_y, dtype=torch.long)
    prepend_x = torch.tensor(data_model.prepend_x, dtype=torch.double)
    prepend_y = torch.tensor(data_model.prepend_y, dtype=torch.double)
    append_x = torch.tensor(data_model.append_x, dtype=torch.double)
    append_y = torch.tensor(data_model.append_y, dtype=torch.double)
    normalize_y = torch.tensor(data_model.normalize_y, dtype=torch.double)
    return ExactWassersteinKernel(
        squared=data_model.squared,
        **_lengthscale(data_model, d=len(active_dims)),
        idx_x=idx_x,
        idx_y=idx_y,
        prepend_x=prepend_x,
        prepend_y=prepend_y,
        append_x=append_x,
        append_y=append_y,
        normalize_y=normalize_y,
        normalize_x=data_model.normalize_x,
        order=data_model.order,
        active_dims=active_dims,
    )


def map_PolynomialFeatureInteractionKernel(
    data_model: data_models.PolynomialFeatureInteractionKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> PolynomialFeatureInteractionKernel:
    ks = [
        map(
            k,
            active_dims=active_dims,
            batch_shape=batch_shape,
            features_to_idx_mapper=features_to_idx_mapper,
            **kwargs,
        )
        for k in data_model.kernels
    ]

    return PolynomialFeatureInteractionKernel(
        ks,
        max_degree=data_model.max_degree,
        include_self_interactions=data_model.include_self_interactions,
        outputscale_prior=(
            priors.map(data_model.outputscale_prior, d=len(active_dims))
            if data_model.outputscale_prior is not None
            else None
        ),
    )


def map_WedgeKernel(
    data_model: data_models.WedgeKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> WedgeKernel:
    indicator_func = build_indicator_func(
        data_model.conditions, active_dims, features_to_idx_mapper
    )
    base_kernel_active_dims = compute_base_kernel_active_dims(
        data_model, active_dims, features_to_idx_mapper
    )
    # we compute the active dimensions above, then remove `features` from the base_kernel
    # to avoid re-filtering the active dimensions.
    base_kernel_data_model = data_model.base_kernel.model_copy(
        update={"features": None}
    )
    # The spherical base kernel sees wedge coordinates, which have no
    # correspondence to the surrogate's feature bounds.
    base_mapper = (
        None
        if isinstance(base_kernel_data_model, data_models.SphericalLinearKernel)
        else features_to_idx_mapper
    )
    base_kernel = map(
        data_model=base_kernel_data_model,
        batch_shape=batch_shape,
        active_dims=base_kernel_active_dims,
        features_to_idx_mapper=base_mapper,
        **kwargs,
    )
    return WedgeKernel(
        base_kernel=base_kernel,
        indicator_func=indicator_func,
        active_dims=active_dims,
        ard_num_dims=len(active_dims) if data_model.ard else None,
        **_lengthscale(data_model, d=len(active_dims)),
        angle_prior=(
            priors.map(data_model.angle_prior, d=len(active_dims))
            if data_model.angle_prior is not None
            else None
        ),
        radius_prior=(
            priors.map(data_model.radius_prior, d=len(active_dims))
            if data_model.radius_prior is not None
            else None
        ),
    )


def _filtered_features_to_idx_mapper(
    features_to_idx_mapper: Callable[[List[str]], List[int]],
    input_transform: InputTransform | None,
) -> Callable[[List[str]], List[int]]:
    """Wrap `features_to_idx_mapper` so that it accounts for `FilterFeatures`.

    `features_to_idx_mapper` returns column indices before any `FilterFeatures`
    transform in `input_transform` is applied. The returned mapper returns the
    column indices after these filters and drops features that a filter removes.
    """
    transforms = (
        input_transform.values()
        if isinstance(input_transform, ChainedInputTransform)
        else [input_transform]
    )
    filters = [
        {
            column: index
            for index, column in enumerate(transform.feature_indices.tolist())
        }
        for transform in transforms
        if isinstance(transform, FilterFeatures) and transform.transform_on_train
    ]
    if not filters:
        return features_to_idx_mapper

    def filtered_features_to_idx_mapper(keys: List[str]) -> List[int]:
        indices = features_to_idx_mapper(keys)
        for positions in filters:
            indices = [positions[index] for index in indices if index in positions]
        return sorted(indices)

    return filtered_features_to_idx_mapper


def map_SphericalLinearKernel(
    data_model: data_models.SphericalLinearKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    inputs: Inputs | None = None,
    input_transform: InputTransform | None = None,
    train_X: torch.Tensor | None = None,
    input_preprocessing_specs: InputTransformSpecs | None = None,
    **kwargs,
) -> SphericalLinearKernel:
    bounds = data_model.bounds
    if (
        bounds is None or isinstance(bounds, dict)
    ) and features_to_idx_mapper is not None:
        features_to_idx_mapper = _filtered_features_to_idx_mapper(
            features_to_idx_mapper, input_transform
        )
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    if bounds is None or isinstance(bounds, dict):
        by_dim: dict[int, tuple[float, float]] = {}
        if inputs is not None and features_to_idx_mapper is not None:
            domain_bounds = {}
            for feature in inputs.get(ContinuousInput):
                indices = features_to_idx_mapper([feature.key])
                if (
                    len(indices) == 1
                    and indices[0] in active_dims
                    and not feature.is_fixed()
                ):
                    domain_bounds[feature.key] = (
                        indices[0],
                        (feature.lower_bound, feature.upper_bound),
                    )
            if domain_bounds and input_transform is not None:
                assert train_X is not None and input_preprocessing_specs is not None
                # Use a valid encoded row for columns that the kernel does not use.
                # Preprocessing applies the fitted scaling without relearning it.
                endpoints = train_X[:1].expand(2, -1).clone()
                for key, (_, pair) in domain_bounds.items():
                    (original_index,) = inputs.get_feature_indices(
                        specs=input_preprocessing_specs, feature_keys=[key]
                    )
                    endpoints[:, original_index] = endpoints.new_tensor(pair)
                with torch.no_grad():
                    endpoints = input_transform.preprocess_transform(endpoints)
                by_dim = {
                    index: (endpoints[0, index].item(), endpoints[1, index].item())
                    for index, _ in domain_bounds.values()
                }
            else:
                by_dim = dict(domain_bounds.values())

        for key, pair in (bounds or {}).items():
            if features_to_idx_mapper is None:
                raise ValueError("Keyed bounds require feature indices.")
            try:
                indices = features_to_idx_mapper([key])
            except KeyError:
                raise ValueError(f"Unknown bounds feature '{key}'.") from None
            if len(indices) != 1 or indices[0] not in active_dims:
                raise ValueError(
                    f"Bounds feature '{key}' must be an active scalar input."
                )
            by_dim[indices[0]] = pair
        bounds = [by_dim.get(index, (0.0, 1.0)) for index in active_dims]
    return SphericalLinearKernel(
        batch_shape=batch_shape,
        ard_num_dims=len(active_dims) if data_model.ard else None,
        active_dims=active_dims,
        **_lengthscale(data_model, d=len(active_dims)),
        bounds=bounds,
    )


def map_DownsamplingKernel(
    data_model: data_models.DownsamplingKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> DownsamplingKernel:
    active_dims = _compute_active_dims(data_model, active_dims, features_to_idx_mapper)
    offset_prior = (
        priors.map(data_model.offset_prior, d=1)
        if data_model.offset_prior is not None
        else None
    )
    power_prior = (
        priors.map(data_model.power_prior, d=1)
        if data_model.power_prior is not None
        else None
    )
    return DownsamplingKernel(
        batch_shape=batch_shape,
        active_dims=active_dims,
        offset_prior=offset_prior,
        offset_constraint=(
            priors.map_constraint(
                data_model.offset_constraint or Positive(),
                prior=offset_prior,
            )
        ),
        power_prior=power_prior,
        power_constraint=(
            priors.map_constraint(
                data_model.power_constraint or Positive(),
                prior=power_prior,
            )
        ),
    )


KERNEL_MAP = {
    data_models.RBFKernel: map_RBFKernel,
    data_models.MaternKernel: map_MaternKernel,
    data_models.AdditiveMapSaasKernel: map_AdditiveMapSaasKernel,
    data_models.InfiniteWidthBNNKernel: map_InfiniteWidthBNNKernel,
    data_models.LinearKernel: map_LinearKernel,
    data_models.PolynomialKernel: map_PolynomialKernel,
    data_models.AdditiveKernel: map_AdditiveKernel,
    data_models.MultiplicativeKernel: map_MultiplicativeKernel,
    data_models.ScaleKernel: map_ScaleKernel,
    data_models.TanimotoKernel: map_TanimotoKernel,
    data_models.HammingDistanceKernel: map_HammingDistanceKernel,
    data_models.IndexKernel: map_IndexKernel,
    data_models.PositiveIndexKernel: map_PositiveIndexKernel,
    data_models.WassersteinKernel: map_WassersteinKernel,
    data_models.ExactWassersteinKernel: map_ExactWassersteinKernel,
    data_models.PolynomialFeatureInteractionKernel: map_PolynomialFeatureInteractionKernel,
    data_models.WedgeKernel: map_WedgeKernel,
    data_models.SphericalLinearKernel: map_SphericalLinearKernel,
    data_models.DownsamplingKernel: map_DownsamplingKernel,
}


def map(
    data_model: data_models.AnyKernel,
    batch_shape: torch.Size,
    active_dims: List[int],
    features_to_idx_mapper: Optional[Callable[[List[str]], List[int]]],
    **kwargs,
) -> GpytorchKernel:
    return KERNEL_MAP[data_model.__class__](
        data_model, batch_shape, active_dims, features_to_idx_mapper, **kwargs
    )
