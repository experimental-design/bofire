import bofire.data_models.strategies.api as strategies
import bofire.data_models.strategies.predictives.acqf_optimization
from bofire.data_models.acquisition_functions.api import (
    qEI,
    qLogNEHVI,
    qLogPF,
    qMFHVKG,
    qNegIntPosVar,
    qPI,
)
from bofire.data_models.constraints.api import (
    CategoricalExcludeConstraint,
    InterpointEqualityConstraint,
    LinearEqualityConstraint,
    LinearInequalityConstraint,
    NChooseKConstraint,
    SelectionCondition,
)
from bofire.data_models.domain.api import Constraints, Domain, Inputs, Outputs
from bofire.data_models.features.api import (
    CategoricalInput,
    CategoricalTaskInput,
    ContinuousInput,
    ContinuousOutput,
    ContinuousTaskInput,
    DiscreteInput,
)
from bofire.data_models.llm.provider import AnthropicLLMProvider
from bofire.data_models.objectives.api import (
    MaximizeObjective,
    MaximizeSigmoidObjective,
    MinimizeObjective,
)
from bofire.data_models.samplers.api import (
    LatinHypercubeSampler,
    SobolSampler,
    UniformSampler,
)
from bofire.data_models.strategies.api import (
    AbsoluteMovingReferenceValue,
    ExplicitReferencePoint,
    FixedReferenceValue,
    RelativeMovingReferenceValue,
    RelativeToMaxMovingReferenceValue,
    WeightedScalarization,
)
from bofire.data_models.strategies.convergence_criteria.api import (
    ExpMinRegretGapCriterion,
    HypervolumeImprovementCriterion,
    LogEipcCriterion,
    ObjectiveImprovementCriterion,
    ProbabilisticRegretBoundCriterion,
    ProposalDeviationCriterion,
    UcbLcbRegretBoundCriterion,
)
from bofire.data_models.strategies.llm import _DEFAULT_SYSTEM_PROMPT
from bofire.data_models.surrogates.api import (
    BotorchSurrogates,
    LinearDeterministicSurrogate,
    MultiTaskGPSurrogate,
)
from tests.bofire.data_models.specs.api import domain
from tests.bofire.data_models.specs.specs import Specs


specs = Specs([])
strategy_commons = {
    "acquisition_optimizer": strategies.BotorchOptimizer(
        **{
            "n_raw_samples": 1024,
            "n_restarts": 8,
            "maxiter": 2000,
            "batch_limit": 6,
        }
    ),
    "surrogate_specs": BotorchSurrogates(surrogates=[]).model_dump(),
    "seed": 42,
    "include_infeasible_exps_in_acqf_calc": False,
    "convergence_criterion": None,
}
sobo_commons = {
    **strategy_commons,
    "scalarization": None,
}


specs.add_valid(
    strategies.QparegoStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "acquisition_function": qEI().model_dump(),
        **strategy_commons,
    },
)
specs.add_valid(
    strategies.MoboStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "acquisition_function": qLogNEHVI().model_dump(),
        "ref_point": ExplicitReferencePoint(
            values={
                "o1": AbsoluteMovingReferenceValue(orient_at_best=False, offset=0.0),
                "o2": AbsoluteMovingReferenceValue(orient_at_best=False, offset=0.0),
            }
        ).model_dump(),
        **strategy_commons,
        "convergence_criterion": ProposalDeviationCriterion(
            threshold=0.001, n_consecutive=2
        ).model_dump(),
    },
)

specs.add_valid(
    strategies.MoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                    ContinuousOutput(key="beta", objective=MaximizeObjective()),
                ]
            ),
        ).model_dump(),
        "acquisition_function": qLogNEHVI().model_dump(),
        "ref_point": ExplicitReferencePoint(
            values={
                "alpha": FixedReferenceValue(value=0.5),
                "beta": AbsoluteMovingReferenceValue(offset=1),
            }
        ).model_dump(),
        **strategy_commons,
        "convergence_criterion": HypervolumeImprovementCriterion(
            min_improvement=0.01, n_lookback=5
        ).model_dump(),
    },
)

specs.add_valid(
    strategies.MoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                    ContinuousOutput(key="beta", objective=MaximizeObjective()),
                ]
            ),
        ).model_dump(),
        "acquisition_function": qLogNEHVI().model_dump(),
        "ref_point": ExplicitReferencePoint(
            values={
                "alpha": RelativeMovingReferenceValue(scaling=0.5),
                "beta": RelativeToMaxMovingReferenceValue(scaling=1),
            }
        ).model_dump(),
        **strategy_commons,
    },
)


specs.add_invalid(
    strategies.MoboStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "acquisition_function": qLogNEHVI().model_dump(),
        **strategy_commons,
        "ref_point": {"o1": 0.5, "o3": 10.0},
    },
    error=ValueError,
    message="Provided refpoint do not match the domain",
)


specs.add_valid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
        ).model_dump(),
        **sobo_commons,
        "acquisition_function": qPI(tau=0.1).model_dump(),
        "convergence_criterion": ObjectiveImprovementCriterion(
            min_improvement=0.01, n_lookback=5
        ).model_dump(),
    },
)
# One spec per GP-based convergence criterion, so each criterion is covered by
# the serialization roundtrip tests.
for _gp_criterion in [
    UcbLcbRegretBoundCriterion(noise_variance=0.1, threshold_factor=2.0),
    UcbLcbRegretBoundCriterion(
        noise_variance="cv",
        cv_fold_columns=["f0", "f1", "f2", "f3", "f4"],
        threshold_factor=0.5,
        lcb_method="optimize",
        batch_size=256,
    ),
    ExpMinRegretGapCriterion(threshold_mode="adaptive", delta=0.1),
    ExpMinRegretGapCriterion(
        threshold_mode="median", rate=0.05, start_timing=15, noise_var_override=1e-6
    ),
    ExpMinRegretGapCriterion(threshold_mode="adaptive_median"),
    LogEipcCriterion(lambda_cost=0.5, cost_column="cost", alpha=0.5),
    ProbabilisticRegretBoundCriterion(epsilon=1.0, delta_mod=0.025, delta_est=0.025),
]:
    specs.add_valid(
        strategies.SoboStrategy,
        lambda criterion=_gp_criterion: {
            "domain": Domain(
                inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
                outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
            ).model_dump(),
            **sobo_commons,
            "acquisition_function": qPI(tau=0.1).model_dump(),
            "convergence_criterion": criterion.model_dump(),
        },
    )
specs.add_valid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
        ).model_dump(),
        "acquisition_optimizer": strategies.GeneticAlgorithmOptimizer(
            population_size=4,
            n_max_gen=1,
            n_max_evals=20,
            ga_progress_csv_path="ga_progress_specs.csv",
        ).model_dump(),
        "surrogate_specs": BotorchSurrogates(surrogates=[]).model_dump(),
        "scalarization": None,
        "seed": 42,
        "include_infeasible_exps_in_acqf_calc": False,
        "acquisition_function": qPI(tau=0.1).model_dump(),
    },
)
specs.add_valid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
        ).model_dump(),
        "acquisition_optimizer": strategies.GeneticAlgorithmOptimizer(
            population_size=4,
            n_max_gen=1,
            n_max_evals=20,
            ga_progress_csv_path="ga_progress_specs_2.csv",
        ).model_dump(),
        "surrogate_specs": BotorchSurrogates(surrogates=[]).model_dump(),
        "scalarization": None,
        "seed": 42,
        "include_infeasible_exps_in_acqf_calc": False,
        "acquisition_function": qPI(tau=0.1).model_dump(),
    },
)
for _scalarization in [
    WeightedScalarization(),
    WeightedScalarization(use_output_constraints=False),
    WeightedScalarization(weights={"o1": 0.5, "o2": 2.0}),
    WeightedScalarization(additive_features=["o1", "o2"]),
    WeightedScalarization(additive_features=["o1"], weights={"o2": 3.0}),
]:
    specs.add_valid(
        strategies.SoboStrategy,
        lambda scalarization=_scalarization: {
            "domain": domain.valid().obj().model_dump(),
            **strategy_commons,
            "acquisition_function": qPI(tau=0.1).model_dump(),
            "scalarization": scalarization.model_dump(),
        },
    )
specs.add_valid(
    strategies.ActiveLearningStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key="a",
                        bounds=(0, 1),
                    ),
                    ContinuousInput(
                        key="b",
                        bounds=(0, 1),
                    ),
                ],
            ),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
        ).model_dump(),
        "acquisition_function": qNegIntPosVar(n_mc_samples=2048).model_dump(),
        **strategy_commons,
    },
)

specs.add_invalid(
    strategies.ActiveLearningStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key="a",
                        bounds=(0, 1),
                    ),
                    ContinuousInput(
                        key="b",
                        bounds=(0, 1),
                    ),
                ],
            ),
            outputs=Outputs(
                features=[ContinuousOutput(key="alpha"), ContinuousOutput(key="beta")],
            ),
        ).model_dump(),
        "acquisition_function": qNegIntPosVar(
            n_mc_samples=2048,
            weights={
                "alph_invalid": 0.1,
                "beta_invalid": 0.9,
            },
        ).model_dump(),
        **strategy_commons,
    },
    error=ValueError,
    message="The keys provided for the weights do not match the required keys of the output features.",
)

specs.add_valid(
    strategies.EntingStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "beta": 1.0,
        "bound_coeff": 0.5,
        "acq_sense": "exploration",
        "dist_trafo": "normal",
        "dist_metric": "euclidean_squared",
        "cat_metric": "overlap",
        "num_boost_round": 100,
        "max_depth": 3,
        "min_data_in_leaf": 1,
        "min_data_per_group": 1,
        "verbose": -1,
        "solver_name": "gurobi",
        "solver_verbose": False,
        "solver_params": {},
        "kappa_fantasy": 10.0,
        "convergence_criterion": None,
    },
)

specs.add_valid(
    strategies.RandomStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "seed": 42,
        "max_iters": 1000,
        "num_base_samples": 1000,
        "n_burnin": 1000,
        "n_thinning": 32,
        "fallback_sampler": UniformSampler().model_dump(),
    },
)

specs.add_valid(
    strategies.RandomStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "seed": 42,
        "fallback_sampler": SobolSampler(optimization="random-cd").model_dump(),
    },
)

specs.add_valid(
    strategies.RandomStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "seed": 42,
        "fallback_sampler": LatinHypercubeSampler(scramble=False).model_dump(),
    },
)

specs.add_invalid(
    strategies.RandomStrategy,
    lambda: {
        "domain": domain.valid().obj().model_dump(),
        "fallback_sampling_method": "SOBOL",
    },
    error=ValueError,
    message="Extra inputs are not permitted",
)

for criterion in [
    strategies.AOptimalityCriterion,
    strategies.DOptimalityCriterion,
    strategies.EOptimalityCriterion,
    strategies.GOptimalityCriterion,
    strategies.KOptimalityCriterion,
]:
    for formula in [
        "linear",
        "linear-and-interactions",
        "quadratic",
        "fully-quadratic",
    ]:
        for optimizer in ["ipopt", "pounce", "scipy"]:
            specs.add_valid(
                strategies.DoEStrategy,
                lambda criterion=criterion, formula=formula, optimizer=optimizer: {
                    "domain": domain.valid().obj().model_dump(),
                    "seed": 42,
                    "criterion": criterion(
                        formula=formula, transform_range=None
                    ).model_dump(),
                    "optimizer": optimizer,
                    "optimizer_options": None,
                    "n_restarts": 1,
                    "scip_params": None,
                    "return_fixed_candidates": False,
                },
            )

for optimizer in ["ipopt", "pounce", "scipy"]:
    specs.add_valid(
        strategies.DoEStrategy,
        lambda optimizer=optimizer: {
            "domain": domain.valid().obj().model_dump(),
            "optimizer": optimizer,
            "optimizer_options": {"max_iter": 200, "print_level": 0},
            "criterion": strategies.SpaceFillingCriterion(
                transform_range=[-1, 1]
            ).model_dump(),
            "seed": 42,
            "n_restarts": 3,
            "scip_params": None,
            "return_fixed_candidates": False,
        },
    )


tempdomain = domain.valid().obj()

specs.add_valid(
    strategies.StepwiseStrategy,
    lambda: {
        "domain": tempdomain.model_dump(),
        "steps": [
            strategies.Step(
                strategy_data=strategies.RandomStrategy(domain=tempdomain),
                condition=strategies.NumberOfExperimentsCondition(n_experiments=10),
            ).model_dump(),
            strategies.Step(
                strategy_data=strategies.MoboStrategy(
                    domain=tempdomain,
                    acquisition_function=qLogNEHVI(),
                    acquisition_optimizer=strategies.BotorchOptimizer(batch_limit=1),
                    ref_point=ExplicitReferencePoint(
                        values={
                            "o1": AbsoluteMovingReferenceValue(
                                orient_at_best=False, offset=0.0
                            ),
                            "o2": AbsoluteMovingReferenceValue(
                                orient_at_best=False, offset=0.0
                            ),
                        }
                    ),
                ),
                condition=strategies.NumberOfExperimentsCondition(n_experiments=30),
            ).model_dump(),
        ],
        "seed": 42,
    },
)

specs.add_valid(
    strategies.StepwiseStrategy,
    lambda: {
        "domain": tempdomain.model_dump(),
        "steps": [
            strategies.Step(
                strategy_data=strategies.RandomStrategy(domain=tempdomain),
                condition=strategies.CombiCondition(
                    conditions=[
                        strategies.NumberOfExperimentsCondition(n_experiments=5),
                        strategies.DistinguishableValuesCondition(
                            features={
                                "i1": strategies.DistinguishableParameters(
                                    threshold=0.1, n_different_elements=3
                                ),
                                "o1": strategies.DistinguishableParameters(
                                    threshold=0.5, n_different_elements=2
                                ),
                            }
                        ),
                    ],
                    n_required_conditions=1,
                ),
            ).model_dump(),
            strategies.Step(
                strategy_data=strategies.RandomStrategy(domain=tempdomain),
                condition=strategies.AlwaysTrueCondition(),
            ).model_dump(),
        ],
        "seed": 42,
    },
)

_unknown_key_condition = strategies.DistinguishableValuesCondition(
    features={
        "z": strategies.DistinguishableParameters(threshold=0.5, n_different_elements=3)
    }
)
for condition in [
    _unknown_key_condition,
    strategies.CombiCondition(
        conditions=[
            strategies.NumberOfExperimentsCondition(n_experiments=5),
            _unknown_key_condition,
        ],
        n_required_conditions=1,
    ),
]:
    specs.add_invalid(
        strategies.StepwiseStrategy,
        lambda condition=condition: {
            "domain": tempdomain.model_dump(),
            "steps": [
                strategies.Step(
                    strategy_data=strategies.RandomStrategy(domain=tempdomain),
                    condition=condition,
                ).model_dump(),
                strategies.Step(
                    strategy_data=strategies.RandomStrategy(domain=tempdomain),
                    condition=strategies.AlwaysTrueCondition(),
                ).model_dump(),
            ],
        },
        error=ValueError,
        message=r"\['z'\] missing from the domain",
    )


specs.add_valid(
    strategies.FactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    CategoricalInput(key="alpha", categories=["a", "b", "c"]),
                    DiscreteInput(key="beta", values=[1.0, 2, 3.0, 4.0]),
                ],
            ),
        ).model_dump(),
        "seed": 42,
    },
)

specs.add_valid(
    strategies.ShortestPathStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key="a",
                        bounds=(0, 1),
                        local_relative_bounds=(0.2, 0.2),
                    ),
                    ContinuousInput(
                        key="b",
                        bounds=(0, 1),
                        local_relative_bounds=(0.1, 0.1),
                    ),
                    ContinuousInput(key="c", bounds=(0.1, 0.1)),
                    CategoricalInput(key="d", categories=["a", "b", "c"]),
                ],
            ),
            constraints=Constraints(
                constraints=[
                    LinearEqualityConstraint(
                        features=["a", "b", "c"],
                        coefficients=[1.0, 1.0, 1.0],
                        rhs=1.0,
                    ),
                    LinearInequalityConstraint(
                        features=["a", "b"],
                        coefficients=[1.0, 1.0],
                        rhs=0.95,
                    ),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "start": {"a": 0.8, "b": 0.1, "c": 0.1, "d": "a"},
        "end": {"a": 0.2, "b": 0.7, "c": 0.1, "d": "b"},
        "atol": 1e-6,
    },
)

specs.add_invalid(
    strategies.ShortestPathStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key="a",
                        bounds=(0, 1),
                        local_relative_bounds=(0.2, 0.2),
                    ),
                    ContinuousInput(
                        key="b",
                        bounds=(0, 1),
                        local_relative_bounds=(0.1, 0.1),
                    ),
                    ContinuousInput(key="c", bounds=(0.1, 0.1)),
                    CategoricalInput(key="d", categories=["a", "b", "c"]),
                ],
            ),
            constraints=Constraints(
                constraints=[
                    LinearEqualityConstraint(
                        features=["a", "b", "c"],
                        coefficients=[1.0, 1.0, 1.0],
                        rhs=1.0,
                    ),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "start": {"a": 0.8, "b": 0.1, "c": 0.5, "d": "a"},
        "end": {"a": 0.2, "b": 0.7, "c": 0.1, "d": "a"},
    },
    error=ValueError,
    message="`start` is not a valid candidate.",
)


specs.add_invalid(
    strategies.ShortestPathStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key="a",
                        bounds=(0, 1),
                        local_relative_bounds=(0.2, 0.2),
                    ),
                    ContinuousInput(
                        key="b",
                        bounds=(0, 1),
                        local_relative_bounds=(0.1, 0.1),
                    ),
                    ContinuousInput(key="c", bounds=(0.1, 0.1)),
                    CategoricalInput(key="d", categories=["a", "b", "c"]),
                ],
            ),
            constraints=Constraints(
                constraints=[
                    LinearEqualityConstraint(
                        features=["a", "b", "c"],
                        coefficients=[1.0, 1.0, 1.0],
                        rhs=1.0,
                    ),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "start": {"a": 0.8, "b": 0.1, "c": 0.1, "d": "a"},
        "end": {"a": 0.2, "b": 0.9, "c": 0.1, "d": "a"},
    },
    error=ValueError,
    message="`end` is not a valid candidate.",
)


specs.add_invalid(
    strategies.ShortestPathStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key="a",
                        bounds=(0, 1),
                        local_relative_bounds=(0.2, 0.2),
                    ),
                    ContinuousInput(
                        key="b",
                        bounds=(0, 1),
                        local_relative_bounds=(0.1, 0.1),
                    ),
                    ContinuousInput(key="c", bounds=(0.1, 0.1)),
                    CategoricalInput(key="d", categories=["a", "b", "c"]),
                ],
            ),
            constraints=Constraints(
                constraints=[
                    LinearEqualityConstraint(
                        features=["a", "b", "c"],
                        coefficients=[1.0, 1.0, 1.0],
                        rhs=1.0,
                    ),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "start": {"a": 0.8, "b": 0.1, "c": 0.1, "d": "a"},
        "end": {"a": 0.8, "b": 0.1, "c": 0.1, "d": "a"},
    },
    error=ValueError,
    message="`start` is equal to `end`.",
)


specs.add_invalid(
    strategies.ShortestPathStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key="a",
                        bounds=(0, 1),
                    ),
                    ContinuousInput(
                        key="b",
                        bounds=(0, 1),
                    ),
                    ContinuousInput(key="c", bounds=(0.1, 0.1)),
                    CategoricalInput(key="d", categories=["a", "b", "c"]),
                ],
            ),
            constraints=Constraints(
                constraints=[
                    LinearEqualityConstraint(
                        features=["a", "b", "c"],
                        coefficients=[1.0, 1.0, 1.0],
                        rhs=1.0,
                    ),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "start": {"a": 0.8, "b": 0.1, "c": 0.1, "d": "a"},
        "end": {"a": 0.8, "b": 0.1, "c": 0.1, "d": "a"},
    },
    error=ValueError,
    message="Domain has no local search region.",
)

specs.add_invalid(
    strategies.ShortestPathStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    CategoricalInput(key="d", categories=["a", "b", "c"]),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "start": {"d": "a"},
        "end": {"d": "b"},
    },
    error=ValueError,
    message="Domain has no local search region.",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key=k,
                        bounds=(0, 1),
                        local_relative_bounds=(0.1, 0.1),
                    )
                    for k in ["a", "b", "c"]
                ],
            ),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
            constraints=Constraints(
                constraints=[
                    NChooseKConstraint(
                        features=["a", "b", "c"],
                        min_count=1,
                        max_count=2,
                        none_also_valid=False,
                    ),
                ],
            ),
        ).model_dump(),
        "acquisition_optimizer": strategies.BotorchOptimizer(
            local_search_config=bofire.data_models.strategies.predictives.acqf_optimization.LSRBO(),
        ),
    },
    error=ValueError,
    message="LSR-BO only supported for linear constraints.",
)


specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    CategoricalInput(key="a", categories=["a", "b", "c"]),
                    CategoricalInput(key="b", categories=["ba", "bb", "bc"]),
                    ContinuousInput(key="c", bounds=(0, 1)),
                ]
            ),
            outputs=[ContinuousOutput(key="alpha", objective=MaximizeObjective())],
            constraints=[
                CategoricalExcludeConstraint(
                    features=["a", "b"],
                    conditions=[
                        SelectionCondition(selection=["a"]),
                        SelectionCondition(selection=["ba"]),
                    ],
                )
            ],
        ),
        "acquisition_optimizer": strategies.BotorchOptimizer(
            prefer_exhaustive_search_for_purely_categorical_domains=True,
        ),
    },
    error=ValueError,
    message="CategoricalExcludeConstraints can only be used for pure categorical/discrete search spaces.",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b", "c"]
                ]
            ),
            outputs=[ContinuousOutput(key="alpha", objective=MaximizeObjective())],
        ),
        "acquisition_function": qLogPF(),
    },
    error=ValueError,
    message="At least one constrained objective is required for qLogPF.",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b", "c"]
                ]
            ),
            outputs=[
                ContinuousOutput(
                    key="alpha", objective=MaximizeSigmoidObjective(tp=1, steepness=100)
                ),
                ContinuousOutput(key="beta", objective=MaximizeObjective()),
            ],
        ),
        "acquisition_function": qLogPF(),
        "scalarization": WeightedScalarization(),
    },
    error=ValueError,
    message="qLogPF acquisition function ignores the objectives, so it can't be "
    "combined with a scalarization.",
)

# qLogPF on a domain with several plain objectives, as a feasibility step
specs.add_valid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(
                features=[
                    ContinuousOutput(
                        key="alpha",
                        objective=MaximizeSigmoidObjective(tp=1, steepness=100),
                    ),
                    ContinuousOutput(key="beta", objective=MaximizeObjective()),
                    ContinuousOutput(key="gamma", objective=MaximizeObjective()),
                ]
            ),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qLogPF().model_dump(),
        "scalarization": None,
    },
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=[
                ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                ContinuousOutput(key="beta", objective=MaximizeObjective()),
                ContinuousOutput(key="gamma", objective=None),
            ],
        ),
        "scalarization": WeightedScalarization(weights={"gamma": 2.0}),
    },
    error=ValueError,
    message="Weight given for gamma, which is not an objective of the scalarization.",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=[
                ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                ContinuousOutput(key="beta", objective=MaximizeObjective()),
                ContinuousOutput(key="gamma", objective=None),
            ],
        ),
    },
    error=ValueError,
    message="SoboStrategy without a scalarization can only optimize one objective",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=[
                ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                ContinuousOutput(key="beta", objective=MinimizeObjective()),
            ],
        ),
        "scalarization": WeightedScalarization(additive_features=["alpha"]),
    },
    error=ValueError,
    message="WeightedScalarization can't multiply the objective of beta",
)

specs.add_valid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                    ContinuousOutput(key="beta", objective=MinimizeObjective()),
                ]
            ),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qPI(tau=0.1).model_dump(),
        "scalarization": WeightedScalarization(additive_features=["beta"]).model_dump(),
    },
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=[ContinuousOutput(key="alpha", objective=MaximizeObjective())],
        ),
        "scalarization": WeightedScalarization(),
    },
    error=ValueError,
    message="WeightedScalarization requires at least 2 objectives to combine",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=[
                ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                ContinuousOutput(key="beta", objective=MaximizeObjective()),
            ],
        ),
        "scalarization": WeightedScalarization(additive_features=["gamma"]),
    },
    error=ValueError,
    message="Additive feature given for gamma, which is not an objective of the "
    "scalarization.",
)

specs.add_invalid(
    strategies.MultiFidelityVarianceBasedStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    CategoricalTaskInput(
                        key="task", categories=["task_hf", "task_lf"], fidelities=[0, 1]
                    ),
                ]
            ),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha"),
                    ContinuousOutput(key="beta"),
                ]
            ),
        ),
        "scalarization": WeightedScalarization(),
    },
    error=ValueError,
    message="MultiFidelityVarianceBasedStrategy only supports a single objective",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b", "c"]
                ]
            ),
            outputs=[
                ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                ContinuousOutput(key="beta", objective=MaximizeObjective()),
            ],
        ),
    },
    error=ValueError,
    message="SoboStrategy without a scalarization can only optimize one objective",
)
specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(
                        key=k,
                        bounds=(0, 1),
                        local_relative_bounds=(0.1, 0.1),
                    )
                    for k in ["a", "b", "c"]
                ]
                + [CategoricalInput(key="d", categories=["a", "b", "c"])],
            ),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
            constraints=Constraints(
                constraints=[InterpointEqualityConstraint(features=["a"])],
            ),
        ).model_dump(),
    },
    error=ValueError,
    message="Interpoint constraints can only be used for pure continuous search spaces.",
)


specs.add_valid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "n_repetitions": 1,
        "n_center": 0,
        "n_generators": 0,
        "generator": None,
        "randomize_runorder": False,
    },
)

specs.add_invalid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key=k, bounds=(0, 1)) for k in ["a", "b", "c"]
                ],
            ),
        ).model_dump(),
        "n_generators": 1,
        "generator": "a b ab",
    },
    error=ValueError,
    message="Provide either a generator or n_generators, not both.",
)

specs.add_invalid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                ],
            ),
        ),
        "block_feature_key": "a",
    },
    error=ValueError,
    message="Feature a not found in discrete/categorical features of domain.",
)

specs.add_invalid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    CategoricalInput(
                        key="c",
                        categories=["a", "b", "c"],
                        allowed=[True, False, False],
                    ),
                ],
            ),
        ),
        "block_feature_key": "c",
    },
    error=ValueError,
    message="Feature c has only one allowed category/value, blocking is not possible.",
)

specs.add_invalid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    ContinuousInput(key="c", bounds=(0, 1)),
                    CategoricalInput(
                        key="d",
                        categories=["a", "b", "c"],
                        allowed=[True, True, False],
                    ),
                ],
            ),
        ),
        "block_feature_key": "d",
        "generator": "a b ab",
    },
    error=NotImplementedError,
    message="Blocking is not implemented for custom generators.",
)

specs.add_invalid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                    ContinuousInput(key="c", bounds=(0, 1)),
                    CategoricalInput(
                        key="d",
                        categories=["a", "b", "c"],
                        allowed=[True, True, True],
                    ),
                ],
            ),
        ),
        "block_feature_key": "d",
    },
    error=ValueError,
    message="Number of blocks 3 is not possible with 1 repetitions.",
)


specs.add_invalid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "n_repetitions": 1,
        "n_center": 0,
        "n_generators": 1,
        "generator": None,
    },
    error=ValueError,
    message="Design not possible, as main factors are confounded with each other.",
)

specs.add_invalid(
    strategies.FractionalFactorialStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousInput(key="b", bounds=(0, 1)),
                ],
            ),
        ).model_dump(),
        "seed": 42,
        "n_repetitions": 1,
        "n_center": 0,
        "n_generators": 0,
        "generator": "a b c",
    },
    error=ValueError,
    message="Generator does not match the number of factors.",
)

specs.add_invalid(
    strategies.SoboStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    CategoricalTaskInput(
                        key="task",
                        categories=["task_1", "task_2"],
                        allowed=[True, True],
                    ),
                    ContinuousInput(key="x", bounds=(0, 1)),
                ],
            ),
            outputs=Outputs(features=[ContinuousOutput(key="y")]),
        ).model_dump(),
        "surrogate_specs": BotorchSurrogates(
            surrogates=[
                MultiTaskGPSurrogate(
                    inputs=Inputs(
                        features=[
                            CategoricalTaskInput(
                                key="task",
                                categories=["task_1", "task_2"],
                                allowed=[True, True],
                            ),
                            ContinuousInput(key="x", bounds=(0, 1)),
                        ],
                    ),
                    outputs=Outputs(features=[ContinuousOutput(key="y")]),
                ),
            ],
        ).model_dump(),
    },
    error=ValueError,
    message="Exactly one allowed task category must be specified for strategies with MultiTask models.",
)

specs.add_valid(
    strategies.MultiFidelityVarianceBasedStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    CategoricalTaskInput(
                        key="task", categories=["task_hf", "task_lf"], fidelities=[0, 1]
                    ),
                ]
            ),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
        ).model_dump(),
        **sobo_commons,
        "acquisition_function": qEI().model_dump(),
        "fidelity_thresholds": 0.1,
    },
)

specs.add_invalid(
    strategies.MultiFidelityVarianceBasedStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qEI().model_dump(),
        "fidelity_thresholds": 0.1,
    },
    error=ValueError,
    message="Exactly one task input is required for multi-task GPs.",
)

specs.add_invalid(
    strategies.MultiFidelityVarianceBasedStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    CategoricalTaskInput(
                        key="task", categories=["task_hf", "task_lf"], fidelities=[0, 0]
                    ),
                ]
            ),
            outputs=Outputs(features=[ContinuousOutput(key="alpha")]),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qEI().model_dump(),
        "fidelity_thresholds": 0.1,
    },
    error=ValueError,
    message="Only one task can be the target fidelity",
)

# LLMStrategy specs — uses a single-objective domain
_llm_domain = Domain(
    inputs=Inputs(
        features=[
            ContinuousInput(key="x1", bounds=(0, 1)),
            ContinuousInput(key="x2", bounds=(0, 1)),
            CategoricalInput(key="x3", categories=["a", "b", "c"]),
        ],
    ),
    outputs=Outputs(
        features=[ContinuousOutput(key="y", objective=MaximizeObjective())]
    ),
)

specs.add_valid(
    strategies.LLMStrategy,
    lambda: {
        "domain": _llm_domain.model_dump(),
        "llm": AnthropicLLMProvider(
            model="claude-sonnet-4-20250514",
            api_key_env_var="ANTHROPIC_API_KEY",
        ).model_dump(),
        "seed": 42,
        "model_settings": {},
        "output_retries": 3,
        "n_recent_experiments": None,
        "n_top_experiments": None,
        "system_prompt": _DEFAULT_SYSTEM_PROMPT,
    },
)

specs.add_valid(
    strategies.LLMStrategy,
    lambda: {
        "domain": _llm_domain.model_dump(),
        "llm": AnthropicLLMProvider(
            model="claude-sonnet-4-20250514",
            api_key_env_var="ANTHROPIC_API_KEY",
        ).model_dump(),
        "seed": 42,
        "model_settings": {
            "temperature": 0.7,
            "max_tokens": 4096,
            "thinking": "medium",
        },
        "output_retries": 5,
        "n_recent_experiments": 10,
        "n_top_experiments": 5,
        "system_prompt": "You are a helpful assistant.",
    },
)

specs.add_valid(
    strategies.MultiFidelityHVKGStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousTaskInput(key="task", bounds=(0, 1)),
                ]
            ),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha"),
                    ContinuousOutput(key="beta"),
                ]
            ),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qMFHVKG().model_dump(),
    },
)

specs.add_invalid(
    strategies.MultiFidelityHVKGStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    CategoricalTaskInput(
                        key="task", categories=["task_hf", "task_lf"], fidelities=[0, 1]
                    ),
                ]
            ),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha"),
                    ContinuousOutput(key="beta"),
                ]
            ),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qMFHVKG().model_dump(),
    },
    error=ValueError,
    message="only supports continuous fidelities",
)


specs.add_invalid(
    strategies.MultiFidelityHVKGStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                ]
            ),
            outputs=Outputs(
                features=[ContinuousOutput(key="alpha"), ContinuousOutput(key="beta")]
            ),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qMFHVKG().model_dump(),
    },
    error=ValueError,
    message="Must provide at least one fidelity",
)

specs.add_invalid(
    strategies.MultiFidelityHVKGStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousTaskInput(key="task", bounds=(0, 1)),
                ]
            ),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha"),
                    ContinuousOutput(key="beta"),
                ]
            ),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qMFHVKG().model_dump(),
        "fidelity_cost_model_spec": LinearDeterministicSurrogate(
            inputs=Inputs(
                features=[ContinuousInput(key="a", bounds=(0, 1))],
            ),
            outputs=Outputs(features=[ContinuousOutput(key="cost")]),
            coefficients={"a": 1.0},
            intercept=1.0,
        ),
    },
    error=ValueError,
    message="inputs to the cost model are not fidelities",
)

specs.add_invalid(
    strategies.MultiFidelityHVKGStrategy,
    lambda: {
        "domain": Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="a", bounds=(0, 1)),
                    ContinuousTaskInput(key="task", bounds=(0, 1)),
                    ContinuousTaskInput(key="task_other", bounds=(0, 1)),
                ]
            ),
            outputs=Outputs(
                features=[
                    ContinuousOutput(key="alpha"),
                    ContinuousOutput(key="beta"),
                ]
            ),
        ).model_dump(),
        **strategy_commons,
        "acquisition_function": qMFHVKG().model_dump(),
        "fidelity_cost_model_spec": LinearDeterministicSurrogate(
            inputs=Inputs(
                features=[ContinuousTaskInput(key="task", bounds=(0, 1))],
            ),
            outputs=Outputs(features=[ContinuousOutput(key="cost")]),
            coefficients={"task": 1.0},
            intercept=1.0,
        ),
    },
    error=ValueError,
    message="All fidelities should be included in the cost model",
)
