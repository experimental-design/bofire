import warnings
from typing import Dict, Literal, Union

import numpy as np
import pandas as pd
from pydantic import Field, NonNegativeInt, model_validator

from bofire.data_models.constraints.constraint import IntrapointConstraint
from bofire.data_models.domain.features import Inputs
from bofire.data_models.features.api import ContinuousInput, DiscreteInput


def narrow_gaussian(x, ell=1e-3):
    return np.exp(-0.5 * (x / ell) ** 2)


class NChooseKConstraint(IntrapointConstraint):
    """NChooseK constraint that defines how many ingredients are allowed in a formulation.

    Bounds the *count* of active features rather than a weighted sum of their values,
    which is what distinguishes it from `LinearInequalityConstraint`.
    Each continuous feature needs a lower bound of zero or a positive lower
    bound with `allow_zero=True`.

    Examples:
        >>> NChooseKConstraint(
        ...     features=["x1", "x2", "x3"],
        ...     min_count=1,
        ...     max_count=2,
        ...     none_also_valid=False,
        ... )
    """

    type: Literal["NChooseKConstraint"] = "NChooseKConstraint"
    min_count: NonNegativeInt = Field(
        description="Minimal number of non-zero/active feature values.",
    )
    max_count: NonNegativeInt = Field(
        description="Maximum number of non-zero/active feature values.",
    )
    none_also_valid: bool = Field(
        description="In case that min_count > 0, this flag decides if zero active "
        "features are also allowed.",
    )

    def to_description(self) -> str:
        """Render as ``"Choose 1-3 active features from ['x1', 'x2', 'x3']"``.

        Example::

            >>> c = NChooseKConstraint(features=["x1", "x2", "x3"], min_count=1, max_count=3, none_also_valid=False)
            >>> c.to_description()
            "Choose 1-3 active features from ['x1', 'x2', 'x3']"
        """
        desc = f"Choose {self.min_count}-{self.max_count} active features from {self.features}"
        if self.none_also_valid:
            desc += ", or none"
        if self.context:
            desc += f" — {self.context}"
        return desc

    def validate_inputs(self, inputs: Inputs):
        keys = inputs.get_keys([ContinuousInput, DiscreteInput])
        zero_lower_bound_keys = []
        for f in self.features:
            if f not in keys:
                raise ValueError(
                    f"Feature {f} is not a continuous input feature in the provided Inputs object.",
                )
            feature_ = inputs.get_by_key(f)
            assert isinstance(
                feature_, ContinuousInput
            ), f"Feature {f} is not a ContinuousInput."
            if not (
                feature_.bounds[0] == 0
                or (feature_.bounds[0] > 0 and feature_.allow_zero)
            ):
                raise ValueError(
                    f"Feature {f} must have a lower bound of 0 or a positive lower "
                    f"bound with `allow_zero=True`. Got bounds[0]={feature_.bounds[0]} "
                    f"and allow_zero={feature_.allow_zero}.",
                )
            if feature_.bounds[0] == 0:
                zero_lower_bound_keys.append(f)
        if self.min_count > 0 and zero_lower_bound_keys:
            warnings.warn(
                f"NChooseK features {zero_lower_bound_keys} have a zero lower bound. "
                "The optimizer may set an intended active feature to zero, producing "
                "fewer nonzero features than min_count. Choose meaningful positive "
                "lower bounds with allow_zero=True, or set min_count=0 if no minimum "
                "is required.",
                UserWarning,
                stacklevel=2,
            )

    @model_validator(mode="after")
    def validate_counts(self):
        """Validates if the minimum and maximum of allowed features are smaller than the overall number of features."""
        if self.min_count > len(self.features):
            raise ValueError("min_count must be <= # of features")
        if self.max_count > len(self.features):
            raise ValueError("max_count must be <= # of features")
        if self.min_count > self.max_count:
            raise ValueError("min_values must be <= max_values")

        return self

    def __call__(self, experiments: pd.DataFrame) -> pd.Series:
        """Smooth relaxation of NChooseK constraints by counting zeros with narrow gaussians.

        Args:
            experiments (pd.DataFrame): Data to evaluate the constraint on.

        Returns:
            pd.Series containing the constraint violation for each experiment (row in experiments argument).

        """

        def relu(x):
            return np.maximum(0, x)

        experiments_tensor = experiments[self.features].to_numpy()

        max_count_violation = np.zeros(experiments_tensor.shape[0])
        min_count_violation = np.zeros(experiments_tensor.shape[0])

        if self.max_count != len(self.features):
            max_count_violation = relu(
                -1 * narrow_gaussian(x=experiments_tensor).sum(axis=-1)
                + (len(self.features) - self.max_count),
            )

        if self.min_count > 0:
            min_count_violation = relu(
                narrow_gaussian(x=experiments_tensor).sum(axis=-1)
                - (len(self.features) - self.min_count),
            )

        return pd.Series(
            max_count_violation + min_count_violation,
            index=experiments.index,
        )

    def count_is_valid(self, count: int) -> bool:
        """True if ``count`` non-zero features satisfies this NChooseK band.

        Encodes ``min_count <= count <= max_count`` with the
        ``none_also_valid`` carve-out: when set, ``count == 0`` is also
        accepted regardless of ``min_count``.
        """
        if count > self.max_count:
            return False
        if count >= self.min_count:
            return True
        return self.none_also_valid and count == 0

    def is_fulfilled(self, experiments: pd.DataFrame, tol: float = 1e-6) -> pd.Series:
        """Check if the concurrency constraint is fulfilled for all the rows of the provided dataframe.

        Args:
            experiments (pd.DataFrame): Dataframe to evaluate constraint on.
            tol (float,optional): tolerance parameter. A constraint is considered as not fulfilled
                if the violation is larger than tol. Defaults to 1e-6.

        Returns:
            bool: True if fulfilled else False.

        """
        cols = self.features
        sums = (np.abs(experiments[cols]) > tol).sum(axis=1)

        lower = sums >= self.min_count
        upper = sums <= self.max_count

        if not self.none_also_valid:
            return pd.Series(np.logical_and(lower, upper), index=experiments.index)
        none = sums == 0
        return pd.Series(
            np.logical_or(none, np.logical_and(lower, upper)),
            index=experiments.index,
        )

    def jacobian(self, experiments: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Jacobian not implemented for NChooseK constraints.")

    def hessian(self, experiments: pd.DataFrame) -> Dict[Union[str, int], pd.DataFrame]:
        raise NotImplementedError("Hessian not implemented for NChooseK constraints.")
