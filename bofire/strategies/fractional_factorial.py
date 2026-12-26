import warnings
from typing import Optional, cast

import numpy as np
import pandas as pd
from typing_extensions import Self

from bofire.data_models.domain.domain import Domain
from bofire.data_models.features.api import (
    CategoricalInput,
    ContinuousInput,
    DiscreteInput,
)
from bofire.data_models.strategies.api import FractionalFactorialStrategy as DataModel
from bofire.strategies.progress import AskProgressCallback
from bofire.strategies.strategy import Strategy, make_strategy
from bofire.utils.doe import (
    apply_block_generator,
    fracfact,
    get_block_generator,
    get_generator,
)


class FractionalFactorialStrategy(Strategy):
    def __init__(
        self,
        data_model: DataModel,
        **kwargs,
    ):
        super().__init__(data_model=data_model, **kwargs)
        self.n_repetitions = data_model.n_repetitions
        self.n_center = data_model.n_center
        self.n_generators = data_model.n_generators
        self.generator = data_model.generator
        self.randomize_runoder = data_model.randomize_runorder
        # blocking
        self.block_feature_key = data_model.block_feature_key
        if self.block_feature_key is not None:
            block_feature = self.domain.inputs.get_by_key(self.block_feature_key)
            self.n_blocks = (
                len(block_feature.get_allowed_categories())
                if isinstance(block_feature, CategoricalInput)
                else len(block_feature.values)
            )
        else:
            self.n_blocks = 1

    def _get_continuous_factorial_design(self) -> np.ndarray:
        continuous_inputs = self.domain.inputs.get(ContinuousInput)
        gen = self.generator or get_generator(
            n_factors=len(continuous_inputs),
            n_generators=self.n_generators,
        )
        return fracfact(gen=gen)

    def get_required_number_of_experiments(self) -> int:
        """Return the exact number of experiments produced by this strategy.
                It will be the exact number of points for the configured factorial design
                (full or fractional) with the given parameters.

        The design is the cartesian product of the continuous part and the
        discrete/categorical part
                - Continuous inputs form a two-level factorial design from `fracfact(gen)`.
                    This is full factorial when no generators are used, and fractional
                    factorial when generators are used. The design is repeated
                    `n_repetitions` times plus `n_center` center points.
        - Every discrete/categorical combination repeats that continuous design.
        If there are no continuous inputs, only the discrete/categorical grid is
        returned (no center points are added).
        """

        continuous_inputs = self.domain.inputs.get(ContinuousInput)

        categorical_keys = [
            key
            for key in self.domain.inputs.get_keys([CategoricalInput, DiscreteInput])
            if key != self.block_feature_key
        ]
        categorical_inputs = self.domain.inputs.get_by_keys(categorical_keys)
        n_categorical_combinations = (
            categorical_inputs.get_number_of_categorical_combinations(
                include_semicontinuous=False,
            )
        )

        if len(continuous_inputs) == 0:
            return n_categorical_combinations

        n_corners = len(self._get_continuous_factorial_design())
        n_continuous_points = n_corners * self.n_repetitions + (
            self.n_center * self.n_blocks
        )
        return n_continuous_points * n_categorical_combinations

    def _get_continuous_design(self) -> pd.DataFrame:
        # that is used to store the block information before it is converted to the block_feature_key
        continuous_inputs = self.domain.inputs.get(ContinuousInput)
        design = pd.DataFrame(
            self._get_continuous_factorial_design(),
            columns=continuous_inputs.get_keys(),
        )

        if self.n_blocks > 1:
            if self.n_repetitions % self.n_blocks != 0:
                block_generator = get_block_generator(
                    n_factors=len(continuous_inputs),
                    n_blocks=self.n_blocks,
                    n_repetitions=self.n_repetitions,
                    n_generators=self.n_generators,
                )
                design[self.block_feature_key] = apply_block_generator(
                    design=design.to_numpy(), gen=block_generator
                )
            else:
                design[self.block_feature_key] = 0

        # setup the repetitions
        n_repetitions = max(self.n_repetitions, 1)
        designs = [design.copy() for _ in range(n_repetitions)]
        if self.n_blocks > 1:
            # The blocks of a repetition continue after those of the previous one and
            # start again from the first block once all of them are used.
            n_blocks_per_repetition = design[self.block_feature_key].nunique()
            if (
                n_blocks_per_repetition > self.n_blocks
                or n_blocks_per_repetition * n_repetitions % self.n_blocks != 0
            ):
                raise ValueError(
                    f"The design can't be split into {self.n_blocks} blocks of equal "
                    f"size with {self.n_repetitions} repetitions."
                )
            for i, d in enumerate(designs):
                d[self.block_feature_key] = (
                    d[self.block_feature_key] + i * n_blocks_per_repetition
                ) % self.n_blocks
        design = pd.concat(designs, ignore_index=True)

        # setup the center points
        centers = pd.DataFrame(
            {key: [0] * self.n_center for key in continuous_inputs.get_keys()},
        )

        all_centers = []  # including blocking
        if self.n_blocks > 1:
            centers[self.block_feature_key] = 0
            for i in range(self.n_blocks):
                c = centers.copy()
                c[self.block_feature_key] += i
                all_centers.append(c)
        else:
            all_centers = [centers]

        design = pd.concat([design, *all_centers], ignore_index=True)
        # scale the design to 0 and 1
        design[continuous_inputs.get_keys()] = (
            design[continuous_inputs.get_keys()] + 1.0
        ) / 2.0
        # scale to correct bounds
        lower, upper = continuous_inputs.get_bounds(specs={})
        lower, upper = np.array(lower), np.array(upper)
        design[continuous_inputs.get_keys()] = design[continuous_inputs.get_keys()] * (
            upper - lower
        ).reshape(1, -1) + lower.reshape(1, -1)
        if self.block_feature_key is not None:
            block_feature = self.domain.inputs.get_by_key(self.block_feature_key)
            block_vals = (
                block_feature.get_allowed_categories()
                if isinstance(block_feature, CategoricalInput)
                else block_feature.values
            )
            design[self.block_feature_key] = design[self.block_feature_key].map(
                dict(enumerate(block_vals))
            )
            return design
        return design[continuous_inputs.get_keys()]

    def _get_categorical_design(self) -> pd.DataFrame:
        categorical_keys = [
            key
            for key in self.domain.inputs.get_keys([CategoricalInput, DiscreteInput])
            if key != self.block_feature_key
        ]
        categorical_inputs = self.domain.inputs.get_by_keys(categorical_keys)
        return pd.DataFrame(
            [
                {e[0]: e[1] for e in combi}
                for combi in categorical_inputs.get_categorical_combinations()
            ],
        )

    def _ask(
        self,
        candidate_count: Optional[int] = None,
        progress_callback: Optional[AskProgressCallback] = None,
    ) -> pd.DataFrame:
        if candidate_count is not None:
            warnings.warn(
                "FractionalFactorialStrategy will ignore the specified value of candidate_count. "
                "The strategy automatically determines how many candidates to "
                "propose.",
                UserWarning,
            )
        design = None
        if len(self.domain.inputs.get(ContinuousInput)) > 0:
            design = self._get_continuous_design()
            if len(self.domain.inputs.get(ContinuousInput)) == len(self.domain.inputs):
                return self.randomize_design(design)

        categorical_design = self._get_categorical_design()
        if len(self.domain.inputs.get([CategoricalInput, DiscreteInput])) == len(
            self.domain.inputs
        ):
            return self.randomize_design(categorical_design)

        assert isinstance(design, pd.DataFrame)
        # combine the two designs
        design = design.merge(categorical_design, how="cross").sort_values(
            by=self.domain.inputs.get_keys([CategoricalInput, DiscreteInput]),
            ignore_index=True,
        )
        return self.randomize_design(design)

    def randomize_design(self, design: pd.DataFrame) -> pd.DataFrame:
        """Randomize the run order of the design if `self.randomize_runorder` is True."""
        return (
            design.sample(frac=1, random_state=self._get_seed()).reset_index(drop=True)
            if self.randomize_runoder
            else design
        )

    def has_sufficient_experiments(self) -> bool:
        return True

    @classmethod
    def make(
        cls,
        domain: Domain,
        n_repetitions: int | None = None,
        n_center: int | None = None,
        block_feature_key: str | None = None,
        generator: str | None = None,
        n_generators: int | None = None,
        randomize_runorder: bool | None = None,
        seed: int | None = None,
    ) -> Self:
        """
        Create a new instance of the strategy with the given parameters. This method will create the datamodel
        under the hood and pass it to the constructor of the strategy.
        Args:
            domain: The domain of the strategy.
            n_repetitions: The number of repetitions of the continuous part of the design.
            n_center: The number of center points in the continuous part of the design per block.
            block_feature_key: The feature key to use for blocking the design.
            generator: The generator for the continuous part of the design.
            n_generators: The number of reducing factors.
            randomize_runorder: If true, the run order is randomized, else it is deterministic.
            seed: The seed for the random number generator.
        """
        return cast(Self, make_strategy(cls, DataModel, locals()))
