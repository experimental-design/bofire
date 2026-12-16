import math
from typing import Annotated, ClassVar, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pydantic import Field, PositiveFloat, model_validator
from pydantic.fields import FieldInfo

from bofire.data_models.features.feature import Output, TTransform
from bofire.data_models.features.numerical import NumericalInput
from bofire.data_models.objectives.api import AnyObjective, MaximizeObjective
from bofire.data_models.types import Bounds


class ContinuousInput(NumericalInput):
    """Base class for all continuous input features.

    A continuous input is a *single* descriptor component: it has exactly one descriptor
    level (the feature itself), so each column of the optional ``descriptors`` block holds
    exactly one value. This is what lets a continuous feature act as one component of a
    mixture, blended by a ``WeightedSumFeature`` — on its own the block has no effect on
    the feature's own encoding.

    Examples:
        >>> ContinuousInput(key="temperature", bounds=(20, 80))

        As one component of a mixture, carrying the properties of the substance whose
        amount it holds — one value per column, one SMILES:

        >>> ContinuousInput(
        ...     key="ethanol",
        ...     bounds=(0, 1),
        ...     descriptors=Descriptors(
        ...         columns={"logP": [-0.3], "MW": [46.0]},
        ...         structure=["CCO"],
        ...     ),
        ... )
    """

    type: Literal["ContinuousInput"] = "ContinuousInput"
    order_id: ClassVar[int] = 1

    bounds: Bounds = Field(
        description="Lower and upper bound of the feature. Unbounded and partially "
        "bounded features are not supported.",
    )
    local_relative_bounds: Optional[
        Annotated[List[PositiveFloat], Field(min_length=2, max_length=2)]
    ] = Field(
        default=None,
        description="How far below and above a reference value a candidate may move, "
        "used by strategies that restrict each step to a local search region. If not "
        "provided, the full `bounds` are available at every step.",
    )
    stepsize: Optional[PositiveFloat] = Field(
        default=None,
        description="Spacing of the allowed values between the bounds. If not "
        "provided, the feature is continuous.",
    )
    allow_zero: bool = Field(
        default=False,
        description="Whether the feature may also take the value zero, in addition to "
        "values within `bounds`, making it semi-continuous. Use this for an ingredient "
        "that can be left out entirely, where being absent is a different state from "
        "being present in a small amount. Requires a positive lower bound.",
    )

    @property
    def lower_bound(self) -> float:
        return self.bounds[0]

    @property
    def upper_bound(self) -> float:
        return self.bounds[1]

    @property
    def is_semicontinuous(self) -> bool:
        """True iff the feasible region is the disconnected union
        ``{0} ∪ [lb, ub]`` — i.e., ``allow_zero=True`` *and* a strictly
        positive lower bound. Used by NChooseK pruning and the BoTorch
        optimizer-routing logic to detect features that need the
        semi-continuous handling path.
        """
        return self.allow_zero and self.bounds[0] > 0

    def _description_prefix(self) -> str:
        """Leading description string identifying this feature kind."""
        return f"Continuous, bounds [{self.bounds[0]}, {self.bounds[1]}]"

    def to_pydantic_field(self) -> Tuple[type, FieldInfo]:
        """Return ``(float, Field(ge=..., le=..., description=...))```.

        Subclasses customize the output by overriding ``_description_prefix``
        and/or ``_extra_description_parts``.

        Examples:
            >>> feat = ContinuousInput(key="temp", bounds=(20.0, 200.0), context="Temperature in C")
            >>> field_type, field_info = feat.to_pydantic_field()
            >>> # field_type = float
            >>> # field_info has ge=20.0, le=200.0
            >>> # description = "Continuous, bounds [20.0, 200.0] — Temperature in C"
        """
        desc_parts = [self._description_prefix(), *self._extra_description_parts()]
        lower = self.bounds[0]
        if self.allow_zero:
            lower = min(0.0, lower)
            desc_parts.append("can also be 0 (inactive)")
        if self.context:
            desc_parts.append(self.context)
        return (
            float,
            Field(ge=lower, le=self.bounds[1], description=" — ".join(desc_parts)),
        )

    @model_validator(mode="after")
    def validate_step_size(self):
        if self.stepsize is None:
            return self
        lower, upper = self.bounds
        if lower == upper and self.stepsize is not None:
            raise ValueError(
                "Stepsize cannot be provided for a fixed continuous input.",
            )
        range = upper - lower

        if range / self.stepsize < 1:
            raise ValueError(
                "Stepsize is too big for provided range.",
            )

        return self

    @model_validator(mode="after")
    def validate_allow_zero(self):
        if not self.allow_zero:
            return self
        lower, upper = self.bounds
        # When both bounds are exactly zero the feature is pinned to zero
        # (e.g. by NChooseK deactivation), which is always valid regardless
        # of allow_zero.
        if lower == 0.0 and upper == 0.0:
            return self
        if lower <= 0.0:
            raise ValueError(
                "If `allow_zero==True`, the lower bound must be positive, so that "
                "zero lies below the bounds."
            )
        # A positively-fixed feature with allow_zero=True would have the
        # disjoint feasible set ``{0} ∪ {v}`` — a 2-point discrete set
        # masquerading as a semi-continuous fixed feature. The intent is
        # ambiguous (is the feature really fixed, or really binary?), so
        # we reject it. Users who want a 2-point set should use
        # ``DiscreteInput(values=[0, v])``.
        if lower == upper:
            raise ValueError(
                "`allow_zero=True` is not compatible with a positively-fixed "
                "feature (`bounds[0] == bounds[1] > 0`). The resulting feasible "
                "set `{0, v}` is a 2-point discrete set, not a continuous "
                "feature. Use `DiscreteInput(values=[0, v])` instead."
            )

        return self

    def _get_allowed_steps(self) -> List[float]:
        """Method to get the allowed steps of the feature.

        Returns:
            List[float]: The allowed steps of the feature

        """
        if self.stepsize is None:
            return []
        lower, upper = self.bounds

        n_steps = math.ceil((upper - lower) / self.stepsize)
        allowed_vals = np.linspace(lower, lower + n_steps * self.stepsize, n_steps + 1)
        # set the last value of allowed_vals to upper
        allowed_vals[-1] = upper
        return list(allowed_vals)

    def round(self, values: pd.Series) -> pd.Series:
        """Round values to the stepsize of the feature. If no stepsize is provided return the
        provided values.

        Args:
            values (pd.Series): The values that should be rounded.

        Returns:
            pd.Series: The rounded values

        """
        if self.stepsize is None:
            return values
        self.validate_candidental(values=values)

        steps = np.array(self._get_allowed_steps())

        return values.apply(
            lambda x: steps[np.argmin(np.abs(steps - x))]
        )  # ty: ignore[invalid-return-type]

    def is_fulfilled(self, values: pd.Series, noise: float = 10e-6) -> pd.Series:
        """Method to check if the values are within the bounds of the feature.

        Args:
            values: A series with values for the input feature.
            noise: A small value to allow for numerical errors. Defaults to 10e-6.

        Returns:
            A series with boolean values indicating if the input feature is fulfilled.
        """
        within_bounds = (values >= self.lower_bound - noise) & (
            values <= self.upper_bound + noise
        )
        zero_and_allowed = (values.abs() <= noise) & self.allow_zero
        return within_bounds | zero_and_allowed

    def validate_candidental(self, values: pd.Series) -> pd.Series:
        """Method to validate the suggested candidates

        Args:
            values (pd.Series): A dataFrame with candidates

        Raises:
            ValueError: when non numerical values are passed
            ValueError: when values are larger than the upper bound of the feature
            ValueError: when values are lower than the lower bound of the feature

        Returns:
            pd.Series: The passed dataFrame with candidates

        """
        noise = 10e-6
        values = super().validate_candidental(values)
        non_zero_idcs = (values.abs() > noise) | (not self.allow_zero)
        if (values[non_zero_idcs] < self.lower_bound - noise).any():
            raise ValueError(
                f"not all values of input feature `{self.key}` are larger than lower bound `{self.lower_bound}` ",
            )
        if (values[non_zero_idcs] > self.upper_bound + noise).any():
            raise ValueError(
                f"not all values of input feature `{self.key}` are smaller than upper bound `{self.upper_bound}` ",
            )
        return values

    def to_unit_range(
        self,
        values: Union[pd.Series, np.ndarray],
        use_observed_bounds: bool = False,
    ) -> Union[pd.Series, np.ndarray]:
        """Maps values linearly from the bounds onto the unit interval, the inverse
        of `from_unit_range`.

        Args:
            values: Values to be transformed.
            use_observed_bounds: If True, use the bounds spanned by the feature
                bounds and the passed values instead of the feature bounds alone.

        Raises:
            ValueError: if the bounds used are equal.

        Returns:
            The transformed values.
        """
        if use_observed_bounds:
            (lower,), (upper,) = self.get_bounds(transform_type=None, values=values)
            if lower == upper:
                raise ValueError("Fixed feature cannot be transformed to unit range.")
        else:
            if self.is_fixed():
                raise ValueError("Fixed feature cannot be transformed to unit range.")
            lower, upper = self.lower_bound, self.upper_bound

        allowed_range = upper - lower
        return (values - lower) / allowed_range

    def from_unit_range(
        self,
        values: Union[pd.Series, np.ndarray],
    ) -> Union[pd.Series, np.ndarray]:
        """Maps values of the unit interval linearly onto the bounds, the inverse of
        `to_unit_range`.

        Args:
            values: Values in [0, 1].

        Raises:
            ValueError: if the feature is fixed.

        Returns:
            The values between the lower and the upper bound.
        """
        if self.is_fixed():
            raise ValueError("Fixed feature cannot be transformed from unit range.")

        allowed_range = self.upper_bound - self.lower_bound

        return (values * allowed_range) + self.lower_bound

    def sample(self, n: int, seed: Optional[int] = None) -> pd.Series:
        """Draw random samples from the feature.

        Args:
            n (int): number of samples.
            seed (int, optional): random seed. Defaults to None.

        Returns:
            pd.Series: drawn samples.

        """
        return pd.Series(
            name=self.key,
            data=np.random.default_rng(seed=seed).uniform(
                self.lower_bound,
                self.upper_bound,
                n,
            ),
        )

    def get_bounds(
        self,
        transform_type: Optional[TTransform] = None,
        values: Optional[pd.Series] = None,
        reference_value: Optional[float] = None,
        relax_allow_zero: bool = False,
    ) -> Tuple[List[float], List[float]]:
        assert transform_type is None
        if reference_value is not None and values is not None:
            raise ValueError("Only one can be used, `local_value` or `values`.")

        # Effective lower bound: 0 for semi-continuous features when the
        # caller asks for the convex-relaxation view. (Fixed semi-
        # continuous features are forbidden by the `allow_zero` validator,
        # so the `is_semicontinuous` check below implies `not is_fixed()`.)
        effective_lower = self.lower_bound
        if relax_allow_zero and self.is_semicontinuous:
            effective_lower = 0.0

        if values is None:
            if reference_value is None or self.is_fixed():
                return [effective_lower], [self.upper_bound]

            local_relative_bounds = self.local_relative_bounds or (
                math.inf,
                math.inf,
            )

            return [
                max(
                    reference_value - local_relative_bounds[0],
                    effective_lower,
                ),
            ], [
                min(
                    reference_value + local_relative_bounds[1],
                    self.upper_bound,
                ),
            ]

        lower = min(effective_lower, values.min())
        upper = max(self.upper_bound, values.max())
        return [lower], [upper]

    def __str__(self) -> str:
        """Method to return a string of lower and upper bound

        Returns:
            str: String of a list with lower and upper bound

        """
        return f"[{self.lower_bound},{self.upper_bound}]"


class ContinuousOutput(Output):
    """A numerical quantity measured for each candidate.

    Examples:
        >>> ContinuousOutput(key="yield", objective=MaximizeObjective())
    """

    type: Literal["ContinuousOutput"] = "ContinuousOutput"
    order_id: ClassVar[int] = 9
    unit: Optional[str] = Field(
        default=None,
        description="Unit the output is measured in, for example 'g/l'. Recorded for "
        "documentation; it is not used in any computation.",
    )

    objective: Optional[AnyObjective] = Field(
        default_factory=lambda: MaximizeObjective(),
        description="How this output should be optimized. Defaults to maximization. "
        "Set to None for an output that is modelled and reported but not optimized.",
    )

    def to_description(self) -> str:
        """Return a human-readable description combining objective and context.

        Examples:
            >>> feat = ContinuousOutput(key="yield", objective=MaximizeObjective(), context="Target >90%")
            >>> feat.to_description()
            'yield: Maximize — Target >90%'
        """
        parts = [self.key]
        if self.objective is not None:
            parts.append(self.objective.to_description())
        if self.context:
            parts.append(self.context)
        return ": ".join(parts[:2]) + (" — " + parts[2] if len(parts) > 2 else "")

    def __call__(self, values: pd.Series, values_adapt: pd.Series) -> pd.Series:
        if self.objective is None:
            return pd.Series(
                data=[np.nan for _ in range(len(values))],
                index=values.index,
                name=values.name,
            )
        return self.objective(values, values_adapt)  # ty: ignore[invalid-return-type]

    def validate_experimental(self, values: pd.Series) -> pd.Series:
        try:
            values = pd.to_numeric(values, errors="raise").astype("float64")
        except ValueError:
            raise ValueError(
                f"not all values of input feature `{self.key}` are numerical",
            )
        return values

    def __str__(self) -> str:
        return "ContinuousOutputFeature"
