import itertools
from typing import Any, Optional

import botorch
import pandas as pd
import torch
from botorch.models import ModelList
from botorch.models.transforms.input import ChainedInputTransform, FilterFeatures

from bofire.data_models.domain.api import Inputs, Outputs
from bofire.data_models.surrogates.api import BotorchSurrogates as DataModel
from bofire.data_models.surrogates.botorch_surrogates import (
    check_surrogates_compatibility,
)
from bofire.data_models.types import InputTransformSpecs
from bofire.surrogates.mapper import map as map_surrogate
from bofire.surrogates.trainable import TrainableSurrogate


class BotorchSurrogates:
    surrogates: Any

    def __init__(
        self,
        data_model: DataModel,
        re_init_kwargs: Optional[list[dict]] = None,
        **kwargs,
    ):
        if re_init_kwargs is None:
            re_init_kwargs = [{} for _ in data_model.surrogates]
        self.surrogates = [
            map_surrogate(model, **kwargs_)
            for (model, kwargs_) in zip(data_model.surrogates, re_init_kwargs)
        ]

    @property
    def input_preprocessing_specs(self) -> InputTransformSpecs:
        return {
            key: value
            for model in self.surrogates
            for key, value in model.input_preprocessing_specs.items()
        }

    def fit(self, experiments: pd.DataFrame):
        for model in self.surrogates:
            if isinstance(model, TrainableSurrogate):
                model.fit(experiments)

    @property
    def outputs(self) -> Outputs:
        return Outputs(
            features=list(
                itertools.chain.from_iterable(
                    [model.outputs.get() for model in self.surrogates],
                ),
            ),
        )

    @property
    def re_init_kwargs(self) -> list[dict]:
        re_init_kwargs = []
        for model in self.surrogates:
            re_init_kwargs.append(model.re_init_kwargs)
        return re_init_kwargs

    def _check_compability(self, inputs: Inputs, outputs: Outputs):
        check_surrogates_compatibility(
            surrogates=self.surrogates,
            model_outputs=self.outputs,
            inputs=inputs,
            outputs=outputs,
        )

    def compatibilize(self, inputs: Inputs, outputs: Outputs) -> ModelList:
        # TODO: add sync option
        # check if models are compatible to provided inputs and outputs
        # of the optimization domain
        self._check_compability(inputs=inputs, outputs=outputs)
        features2idx, _ = inputs._get_transform_info(self.input_preprocessing_specs)
        all_gp = True
        botorch_models = []
        # we sort the models by sorting them with their occurrence in outputs
        for output_feature_key in outputs.get_keys():
            # get the corresponding model
            model = {model.outputs[0].key: model for model in self.surrogates}[
                output_feature_key
            ]
            if model.model is None:
                raise ValueError(
                    f"Surrogate for output feature {output_feature_key} not fitted.",
                )
            # in case that inputs are complete we do not need to adjust anything
            if len(model.inputs) == len(inputs):
                botorch_models.append(model.model)
            # in this case we have to care for the indices
            if len(model.inputs) < len(inputs):
                indices = []
                for key in model.inputs.get_keys():
                    indices += features2idx[key]
                features_filter = FilterFeatures(
                    feature_indices=torch.tensor(indices, dtype=torch.int64),
                    transform_on_train=False,
                )
                if (
                    hasattr(model.model, "input_transform")
                    and model.model.input_transform is not None
                ):
                    model.model.input_transform = ChainedInputTransform(
                        tcompatibilize=features_filter,
                        tf2=model.model.input_transform,
                    )
                else:
                    model.model.input_transform = features_filter

                botorch_models.append(model.model)
            if isinstance(model.model, botorch.models.SingleTaskGP) is False:
                all_gp = False

        if len(botorch_models) == 1:
            return botorch_models[0]
        if all_gp:
            return botorch.models.ModelListGP(*botorch_models)
        return ModelList(*botorch_models)
