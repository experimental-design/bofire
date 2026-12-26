from typing import Literal, Optional, Sequence, Union

from pydantic import Field, field_validator

from bofire.data_models.constraints.condition import Condition
from bofire.data_models.kernels.categorical import HammingDistanceKernel
from bofire.data_models.kernels.continuous import (
    LinearKernel,
    MaternKernel,
    RBFKernel,
    SphericalLinearKernel,
)
from bofire.data_models.kernels.kernel import ARDKernel, Kernel, LengthscaleKernel
from bofire.data_models.priors.api import AnyPrior


class ConditionalEmbeddingKernel(Kernel):
    """A kernel that transforms inputs into an embedding space, to encode conditional
    dependence on other input features.

    By default, all features are passed to the base kernel. It is generally advised
    that indicator features - those that only exist to indicate whether another
    feature is active - not be included in `base_kernel.features`, since they
    will not provide any useful information beyond their role as an indicator. This
    avoids "double-dipping" these indicator features.

    Examples:
        A feature conditional on another, and one conditional on itself:

        >>> conditions = [
        ...     # only use the catalyst concentration if a catalyst is present
        ...     (
        ...         "catalyst_concentration",
        ...         "catalyst",
        ...         SelectionCondition(selection=["Pt", "Pd"]),
        ...     ),
        ...     # only use the acid concentration where it is non-zero
        ...     ("acid_concentration", "acid_concentration", NonZeroCondition()),
        ... ]
        >>> ConditionalEmbeddingKernel(
        ...     base_kernel=LinearKernel(), conditions=conditions
        ... )
    """

    base_kernel: Union[
        RBFKernel,
        SphericalLinearKernel,
        MaternKernel,
        LinearKernel,
        HammingDistanceKernel,
        # AdditiveKernel,
        # MultiplicativeKernel,
        # ScaleKernel,
    ] = Field(
        description="Kernel applied to the embedded inputs. Its own lengthscale "
        "settings are ignored; configure the lengthscale on this kernel instead.",
    )

    conditions: Sequence[tuple[str, str, Condition]] = Field(
        description="Which feature is active under which circumstances, as triples of "
        "the dependent feature, the feature it depends on, and the condition that must "
        "hold. A feature may depend on itself, which expresses that it is only relevant "
        "to the model under some conditions, e.g. if it is positive.",
    )


class WedgeKernel(ARDKernel, LengthscaleKernel, ConditionalEmbeddingKernel):
    """Conditional kernel embedding each input into a wedge-shaped space.

    Two points that both leave a feature inactive have the same embedding for it,
    whatever value that inactive feature nominally holds. That is what stops a
    conditionally irrelevant dimension from contributing to the covariance.
    """

    type: Literal["WedgeKernel"] = "WedgeKernel"
    angle_prior: Optional[AnyPrior] = Field(
        default=None,
        description="Prior over the wedge's opening angle, which sets the distance "
        "between the lower and upper bound of the feature, when active, in the "
        "embedded space.",
    )
    radius_prior: Optional[AnyPrior] = Field(
        default=None,
        description="Prior over the wedge's inverse radius, which sets the distance between "
        "the inactive point and the active points in the embedded space.",
    )

    @field_validator("base_kernel")
    @classmethod
    def validate_base_kernel(cls, base_kernel):
        if isinstance(base_kernel, SphericalLinearKernel) and (
            base_kernel.bounds is None or isinstance(base_kernel.bounds, dict)
        ):
            raise ValueError(
                f"{cls.__name__} with a SphericalLinearKernel as base_kernel requires "
                "explicit bounds as a pair or a list of pairs, since the bounds of "
                "the embedded inputs cannot be derived from the features."
            )
        lengthscale_attrs = ("lengthscale_prior", "lengthscale_constraint")
        for attr in lengthscale_attrs:
            if getattr(base_kernel, attr, None) is not None:
                raise ValueError(
                    f"When using a {cls.__name__}, the base_kernel must not have "
                    f"a {attr} provided, since this will be ignored."
                )
        return base_kernel
