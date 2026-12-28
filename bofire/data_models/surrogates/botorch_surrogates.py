import itertools
from collections.abc import Iterator, Sequence
from typing import Any, List, Type

from pydantic import Field, field_validator

from bofire.data_models.base import BaseModel
from bofire.data_models.domain.api import Inputs, Outputs
from bofire.data_models.features._descriptor_spec import DescriptorSpec
from bofire.data_models.features.api import (
    CategoricalInput,
    ContinuousInput,
    DiscreteInput,
    Input,
)
from bofire.data_models.kernels.molecular import TanimotoKernel
from bofire.data_models.surrogates.botorch import BotorchSurrogate
from bofire.data_models.surrogates.deterministic import (
    CategoricalDeterministicSurrogate,
    LinearDeterministicSurrogate,
)
from bofire.data_models.surrogates.empirical import EmpiricalSurrogate
from bofire.data_models.surrogates.fully_bayesian import (
    FullyBayesianSingleTaskGPSurrogate,
)
from bofire.data_models.surrogates.map_saas import EnsembleMapSaasSingleTaskGPSurrogate
from bofire.data_models.surrogates.mlp import (
    ClassificationMLPEnsemble,
    RegressionMLPEnsemble,
)
from bofire.data_models.surrogates.multi_task_gp import MultiTaskGPSurrogate
from bofire.data_models.surrogates.random_forest import RandomForestSurrogate
from bofire.data_models.surrogates.selection import SelectionSurrogate
from bofire.data_models.surrogates.single_task_gp import SingleTaskGPSurrogate
from bofire.data_models.surrogates.surrogate import Surrogate
from bofire.data_models.types import InputTransformSpecs
from bofire.data_models.unions import tagged_union


_BOTORCH_SURROGATE_TYPES: List[Type[Surrogate]] = [
    EmpiricalSurrogate,
    RandomForestSurrogate,
    SingleTaskGPSurrogate,
    RegressionMLPEnsemble,
    ClassificationMLPEnsemble,
    FullyBayesianSingleTaskGPSurrogate,
    LinearDeterministicSurrogate,
    CategoricalDeterministicSurrogate,
    MultiTaskGPSurrogate,
    EnsembleMapSaasSingleTaskGPSurrogate,
    SelectionSurrogate,
]

AnyBotorchSurrogate = tagged_union(*_BOTORCH_SURROGATE_TYPES)


def register_botorch_surrogate(
    data_model_cls: Type[BotorchSurrogate],
) -> None:
    """Register a custom BotorchSurrogate type so it is accepted by BotorchSurrogates.

    This appends the type to the internal registry, rebuilds the
    ``AnyBotorchSurrogate`` discriminated union, and calls ``model_rebuild``
    on ``BotorchSurrogates`` so that Pydantic picks up the new type.

    Args:
        data_model_cls: A concrete subclass of ``BotorchSurrogate``.

    Raises:
        ValueError: If a different botorch surrogate with the same ``type``
            discriminator is already registered.
    """
    from bofire.data_models._register_utils import register_into

    global AnyBotorchSurrogate
    if not register_into(
        _BOTORCH_SURROGATE_TYPES, data_model_cls, kind="botorch surrogate"
    ):
        return
    AnyBotorchSurrogate = tagged_union(*_BOTORCH_SURROGATE_TYPES)
    new_annotation = List[AnyBotorchSurrogate]
    BotorchSurrogates.__annotations__["surrogates"] = new_annotation
    BotorchSurrogates.model_fields["surrogates"].annotation = new_annotation
    BotorchSurrogates.model_rebuild(force=True)


def _iter_tanimoto_fingerprints(kernel: Any, key: str) -> Iterator[DescriptorSpec]:
    """Yield ``DescriptorSpec`` instances from ``TanimotoKernel`` nodes targeting ``key``."""
    if isinstance(kernel, TanimotoKernel):
        if (
            kernel.fingerprints is not None
            and kernel.features is not None
            and key in kernel.features
        ):
            yield kernel.fingerprints
    base_kernel = getattr(kernel, "base_kernel", None)
    if base_kernel is not None:
        yield from _iter_tanimoto_fingerprints(base_kernel, key)
    kernels = getattr(kernel, "kernels", None)
    if kernels is not None:
        for subkernel in kernels:
            yield from _iter_tanimoto_fingerprints(subkernel, key)


def _descriptor_specs_for_feature(model: Any, key: str) -> list[DescriptorSpec]:
    """Return every ``DescriptorSpec`` on ``model`` that consumes descriptors of ``key``."""
    options = getattr(model, "options", None)
    if isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        specs: list[DescriptorSpec] = []
        for option in options:
            specs.extend(_descriptor_specs_for_feature(option, key))
        return specs

    specs = []
    categorical_encodings = getattr(model, "categorical_encodings", None) or {}
    enc = categorical_encodings.get(key)
    if isinstance(enc, DescriptorSpec):
        specs.append(enc)

    engineered_features = getattr(model, "engineered_features", None)
    if engineered_features is not None:
        for ef in engineered_features.get():
            if isinstance(ef, DescriptorSpec) and key in ef.features:
                specs.append(ef)

    kernel = getattr(model, "kernel", None)
    if kernel is not None:
        specs.extend(_iter_tanimoto_fingerprints(kernel, key))

    return specs


def _check_descriptors_compatibility(
    feat: Input, other_feat: Input, model: Any
) -> None:
    """Verify that any descriptor columns and structures ``model`` uses match ``other_feat``."""
    specs = _descriptor_specs_for_feature(model, feat.key)
    if not specs:
        return

    feat_descriptors = getattr(feat, "descriptors", None)
    other_descriptors = getattr(other_feat, "descriptors", None)
    if feat_descriptors is None:
        if other_descriptors is not None:
            raise ValueError(
                f"Features with key {feat.key} are incompatible: "
                f"descriptors differ (None vs {other_descriptors})."
            )
        return
    if other_descriptors is None:
        raise ValueError(
            f"Features with key {feat.key} are incompatible: "
            f"descriptors differ ({feat_descriptors} vs None)."
        )

    for spec in specs:
        for col in spec._static_columns(feat_descriptors):
            if col not in other_descriptors.columns:
                raise ValueError(
                    f"Features with key {feat.key} are incompatible: "
                    f"descriptor column '{col}' missing in domain feature."
                )
            if feat_descriptors.columns[col] != other_descriptors.columns[col]:
                raise ValueError(
                    f"Features with key {feat.key} are incompatible: "
                    f"descriptor column '{col}' differs "
                    f"({feat_descriptors.columns[col]} vs {other_descriptors.columns[col]})."
                )
        if (
            spec.generators
            and feat_descriptors.structure != other_descriptors.structure
        ):
            raise ValueError(
                f"Features with key {feat.key} are incompatible: "
                f"descriptor structure differs "
                f"({feat_descriptors.structure} vs {other_descriptors.structure})."
            )


def _check_feature_compatibility(feat: Input, other_feat: Input, model: Any) -> None:
    """Check whether surrogate feature ``feat`` is usable for domain feature ``other_feat``."""
    if type(feat) is not type(other_feat):
        raise ValueError(
            f"Features with key {feat.key} are incompatible: "
            f"types differ ({type(feat).__name__} vs {type(other_feat).__name__})."
        )

    if isinstance(feat, ContinuousInput):
        assert isinstance(other_feat, ContinuousInput)
        if not (
            feat.allow_zero
            and other_feat.lower_bound == 0.0
            and other_feat.upper_bound == 0.0
        ) and (
            feat.lower_bound > other_feat.lower_bound
            or feat.upper_bound < other_feat.upper_bound
        ):
            raise ValueError(
                f"Features with key {feat.key} are incompatible: "
                f"bounds differ ({feat.bounds} vs {other_feat.bounds})."
            )
        if (
            other_feat.is_semicontinuous
            and not feat.allow_zero
            and feat.lower_bound > 0
        ):
            raise ValueError(
                f"Features with key {feat.key} are incompatible: "
                f"allow_zero differs ({feat.allow_zero} vs {other_feat.allow_zero}) "
                f"and surrogate bounds {feat.bounds} do not cover 0."
            )
        _check_descriptors_compatibility(feat, other_feat, model)
        return

    if isinstance(feat, DiscreteInput):
        assert isinstance(other_feat, DiscreteInput)
        if not set(other_feat.values).issubset(feat.values):
            raise ValueError(
                f"Features with key {feat.key} are incompatible: "
                f"values differ ({feat.values} vs {other_feat.values})."
            )
        _check_descriptors_compatibility(feat, other_feat, model)
        return

    if isinstance(feat, CategoricalInput):
        assert isinstance(other_feat, CategoricalInput)
        if feat.categories != other_feat.categories:
            raise ValueError(
                f"Features with key {feat.key} are incompatible: "
                f"categories differ ({feat.categories} vs {other_feat.categories})."
            )
        _check_descriptors_compatibility(feat, other_feat, model)
        return

    if feat != other_feat:
        raise ValueError(f"Features with key {feat.key} are incompatible.")


def check_surrogates_compatibility(
    surrogates: Sequence[Any],
    model_outputs: Outputs,
    inputs: Inputs,
    outputs: Outputs,
) -> None:
    """Validate that a collection of surrogates is compatible with domain ``inputs`` and ``outputs``."""
    used_output_feature_keys = model_outputs.get_keys()
    if sorted(used_output_feature_keys) != sorted(outputs.get_keys()):
        raise ValueError("Output features do not match.")
    used_feature_keys = []
    for i, model in enumerate(surrogates):
        if len(model.inputs) > len(inputs):
            raise ValueError(
                f"Model with index {i} has more features than acceptable.",
            )
        for feat in model.inputs:
            try:
                other_feat = inputs.get_by_key(feat.key)
            except KeyError:
                raise ValueError(f"Feature {feat.key} not found.")
            _check_feature_compatibility(feat, other_feat, model)
            if feat.key not in used_feature_keys:
                used_feature_keys.append(feat.key)
    if len(used_feature_keys) != len(inputs):
        raise ValueError("Unused features are present.")


class BotorchSurrogates(BaseModel):
    """The surrogates of a BoTorch strategy, one per output.

    Each surrogate predicts one output; together they cover every output of the
    domain exactly once and use every input of the domain.
    """

    surrogates: List[AnyBotorchSurrogate] = Field(
        description="One surrogate per output, each with exactly one output feature."
    )

    @property
    def input_preprocessing_specs(self) -> InputTransformSpecs:
        return {
            key: value
            for model in self.surrogates
            for key, value in model.input_preprocessing_specs.items()
        }

    @property
    def outputs(self) -> Outputs:
        return Outputs(
            features=list(
                itertools.chain.from_iterable(
                    [model.outputs.get() for model in self.surrogates],
                ),
            ),
        )

    def _check_compability(self, inputs: Inputs, outputs: Outputs):
        check_surrogates_compatibility(
            surrogates=self.surrogates,
            model_outputs=self.outputs,
            inputs=inputs,
            outputs=outputs,
        )

    @field_validator("surrogates")
    @classmethod
    def validate_surrogates(cls, v, values):
        # validate that all surrogates are single output surrogates
        # TODO: this restriction has to be removed at some point
        for model in v:
            if len(model.outputs) != 1:
                raise ValueError("Only single output surrogates allowed.")
        # check that the output feature keys are distinct
        used_output_feature_keys = list(
            itertools.chain.from_iterable([model.outputs.get_keys() for model in v]),
        )
        if len(set(used_output_feature_keys)) != len(used_output_feature_keys):
            raise ValueError("Output feature keys are not unique across surrogates.")
        # get the feature keys present in all surrogates
        used_feature_keys = []
        for model in v:
            for key in model.inputs.get_keys():
                if key not in used_feature_keys:
                    used_feature_keys.append(key)
        # check that the features and preprocessing steps are equal through the surrogates
        for key in used_feature_keys:
            features = [
                model.inputs.get_by_key(key)
                for model in v
                if key in model.inputs.get_keys()
            ]
            preprocessing = [
                model.input_preprocessing_specs[key]
                for model in v
                if key in model.input_preprocessing_specs
            ]
            if all(features) is False:
                raise ValueError(f"Features with key {key} are incompatible.")
            if all(i == preprocessing[0] for i in preprocessing) is False:
                raise ValueError(
                    f"Preprocessing steps for features with {key} are incompatible.",
                )
        return v
