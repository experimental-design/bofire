import math
from itertools import chain

import numpy as np
import pandas as pd
import pytest
import torch
from botorch.acquisition import (
    qExpectedImprovement,
    qLogExpectedImprovement,
    qLogNoisyExpectedImprovement,
    qNoisyExpectedImprovement,
    qProbabilityOfImprovement,
    qSimpleRegret,
    qUpperConfidenceBound,
)
from botorch.acquisition.logei import qLogProbabilityOfFeasibility
from botorch.acquisition.objective import GenericMCObjective, IdentityMCObjective
from botorch.acquisition.thompson_sampling import PathwiseThompsonSampling

import bofire.data_models.strategies.api as data_models
import tests.bofire.data_models.specs.api as specs
from bofire.benchmarks.api import Branin
from bofire.benchmarks.multi import DTLZ2
from bofire.benchmarks.single import Himmelblau, _CategoricalDiscreteHimmelblau
from bofire.data_models.acquisition_functions.api import (
    AnySingleObjectiveAcquisitionFunction,
    pTS,
    qEI,
    qLogEI,
    qLogNEI,
    qLogPF,
    qNEI,
    qPI,
    qSR,
    qUCB,
)
from bofire.data_models.constraints.api import (
    InterpointEqualityConstraint,
    LinearEqualityConstraint,
    NChooseKConstraint,
)
from bofire.data_models.domain.api import Domain, Inputs, Outputs
from bofire.data_models.features.api import ContinuousInput, ContinuousOutput
from bofire.data_models.objectives.api import (
    MaximizeObjective,
    MaximizeSigmoidObjective,
)
from bofire.data_models.strategies.api import BotorchOptimizer, WeightedScalarization
from bofire.data_models.strategies.api import RandomStrategy as RandomStrategyDataModel
from bofire.data_models.strategies.predictives.acqf_optimization import LSRBO
from bofire.data_models.unions import to_list
from bofire.strategies.api import RandomStrategy, SoboStrategy
from bofire.strategies.predictives._nchoosek_pruning import (
    has_nchoosek_linear_overlap,
    is_nchoosek_pruning_applicable,
)
from bofire.utils.torch_tools import tkwargs


def test_SOBO_not_fitted():
    domain = Branin().domain
    strategy = SoboStrategy.make(domain=domain)

    msg = "Model not trained."
    with pytest.raises(AssertionError, match=msg):
        strategy._get_acqfs(2)


@pytest.mark.parametrize(
    "acqf, expected",
    [
        (qEI(), qExpectedImprovement),
        (qNEI(), qNoisyExpectedImprovement),
        (qPI(), qProbabilityOfImprovement),
        (qUCB(), qUpperConfidenceBound),
        (pTS(), PathwiseThompsonSampling),
        (qSR(), qSimpleRegret),
        (qLogEI(), qLogExpectedImprovement),
        (qLogNEI(), qLogNoisyExpectedImprovement),
        (qLogPF(), qLogProbabilityOfFeasibility),
    ],
)
def test_SOBO_get_acqf(acqf, expected):
    # generate data
    benchmark = Himmelblau()

    random_strategy = RandomStrategy(
        data_model=RandomStrategyDataModel(domain=benchmark.domain),
    )

    experiments = benchmark.f(random_strategy.ask(20), return_complete=True)

    if isinstance(acqf, qLogPF):
        benchmark.domain.outputs.features[0].objective = MaximizeSigmoidObjective(
            tp=1.5,
            steepness=2.0,
        )

    data_model = data_models.SoboStrategy(
        domain=benchmark.domain,
        acquisition_function=acqf,
    )
    strategy = SoboStrategy(data_model=data_model)

    strategy.tell(experiments)

    acqfs = strategy._get_acqfs(2)
    assert len(acqfs) == 1

    assert isinstance(acqfs[0], expected)


def test_SOBO_calc_shap():
    benchmark = Himmelblau()
    experiments = benchmark.f(benchmark.domain.inputs.sample(5), return_complete=True)
    samples = benchmark.domain.inputs.sample(2)
    data_model = data_models.SoboStrategy(
        domain=benchmark.domain,
        acquisition_function=qLogEI(),
    )
    strategy = SoboStrategy(data_model=data_model)
    strategy.tell(experiments=experiments)
    strategy.calc_shap(samples)


def test_SOBO_calc_acquisition():
    benchmark = Himmelblau()
    experiments = benchmark.f(benchmark.domain.inputs.sample(10), return_complete=True)
    samples = benchmark.domain.inputs.sample(2)
    data_model = data_models.SoboStrategy(
        domain=benchmark.domain,
        acquisition_function=qLogEI(),
    )
    strategy = SoboStrategy(data_model=data_model)
    strategy.tell(experiments=experiments)
    vals = strategy.calc_acquisition(samples)
    assert len(vals) == 2
    vals = strategy.calc_acquisition(samples, combined=True)
    assert len(vals) == 1


def test_SOBO_init_qUCB():
    beta = 0.5
    acqf = qUCB(beta=beta)

    # generate data
    benchmark = Himmelblau()
    random_strategy = RandomStrategy(
        data_model=RandomStrategyDataModel(domain=benchmark.domain),
    )
    experiments = benchmark.f(random_strategy.ask(20), return_complete=True)

    data_model = data_models.SoboStrategy(
        domain=benchmark.domain,
        acquisition_function=acqf,
    )
    strategy = SoboStrategy(data_model=data_model)
    strategy.tell(experiments)

    acqf = strategy._get_acqfs(2)[0]
    assert acqf.beta_prime == math.sqrt(beta * math.pi / 2)


@pytest.mark.parametrize("include_infeasible", (True, False))
def test_get_acqf_input_tensors_infeasible(include_infeasible):
    benchmark = Himmelblau()
    experiments = benchmark.f(
        benchmark.domain.inputs.sample(10),
        return_complete=True,
    )

    # Create a new domain with bounds (100, 200) - all experiments are outside these bounds
    infeasible_domain = Domain(
        inputs=Inputs(
            features=[
                ContinuousInput(key="x_1", bounds=(100, 200)),
                ContinuousInput(key="x_2", bounds=(100, 200)),
            ]
        ),
        outputs=benchmark.domain.outputs,
    )

    strategy = SoboStrategy.make(
        domain=infeasible_domain,
        include_infeasible_exps_in_acqf_calc=include_infeasible,
    )
    strategy._experiments = experiments
    if not include_infeasible:
        with pytest.warns(
            RuntimeWarning,
            match="No valid and feasible experiments are available for setting up the acquisition function. Check your constraints.",
        ):
            filtered_experiments, _ = strategy.get_acqf_input_tensors()
            assert filtered_experiments.shape[0] == 10
    else:
        X_train, _ = strategy.get_acqf_input_tensors()
        assert X_train.shape[0] == len(experiments)

    if not include_infeasible:
        # Create a new domain with bounds (-6, 0) - some experiments may be outside
        partial_infeasible_domain = Domain(
            inputs=Inputs(
                features=[
                    ContinuousInput(key="x_1", bounds=(-6, 0)),
                    ContinuousInput(key="x_2", bounds=(-6, 0)),
                ]
            ),
            outputs=benchmark.domain.outputs,
        )
        strategy = SoboStrategy.make(domain=partial_infeasible_domain)
        # Add one experiment that's definitely infeasible (x_1=6, x_2=6 is outside bounds)
        # and one that's definitely feasible (x_1=-3, x_2=-3 is inside bounds)
        # This ensures the test doesn't depend on random sampling
        experiments = pd.concat(
            [
                experiments,
                pd.DataFrame(
                    {
                        "x_1": [6.0, -3.0],
                        "x_2": [6.0, -3.0],
                        "y": [700.0, 100.0],
                        "valid_y": [1, 1],
                    }
                ),
            ],
            ignore_index=True,
        )
        assert len(experiments) == 12
        strategy._experiments = experiments
        filtered_experiments, _ = strategy.get_acqf_input_tensors()
        # At least the (6, 6) experiment should be filtered out
        assert filtered_experiments.shape[0] < 12


@pytest.mark.parametrize(
    "acqf, num_candidates",
    [
        (acqf.obj(), num_candidates)
        for acqf in specs.acquisition_functions.valids
        for num_candidates in range(1, 3)
        if isinstance(acqf, to_list(AnySingleObjectiveAcquisitionFunction))  # type: ignore
    ],
)
def test_get_acqf_input(acqf, num_candidates):
    # generate data
    benchmark = Himmelblau()
    random_strategy = RandomStrategy(
        data_model=RandomStrategyDataModel(domain=benchmark.domain),
    )
    experiments = benchmark.f(
        random_strategy._ask(candidate_count=5),
        return_complete=True,  # type: ignore
    )

    data_model = data_models.SoboStrategy(
        domain=benchmark.domain,
        acquisition_function=acqf,
    )
    strategy = SoboStrategy(data_model=data_model)

    strategy.tell(experiments)
    strategy.ask(candidate_count=num_candidates, add_pending=True)

    X_train, X_pending = strategy.get_acqf_input_tensors()

    _, names = strategy.domain.inputs._get_transform_info(
        specs=strategy.surrogate_specs.input_preprocessing_specs,
    )

    assert torch.is_tensor(X_train)
    assert torch.is_tensor(X_pending)
    assert X_train.shape == (
        5,
        len(set(chain(*names.values()))),
    )
    assert X_pending.shape == (  # type: ignore
        num_candidates,
        len(set(chain(*names.values()))),
    )


def _domain_with_sigmoid_output() -> Domain:
    return Domain(
        inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
        outputs=Outputs(
            features=[
                ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                ContinuousOutput(key="beta", objective=MaximizeObjective()),
                ContinuousOutput(
                    key="gamma",
                    objective=MaximizeSigmoidObjective(steepness=10, tp=0.5),
                ),
            ]
        ),
    )


@pytest.mark.parametrize(
    "scalarization, separates",
    [
        (WeightedScalarization(), True),
        (WeightedScalarization(additive_features=["alpha", "beta"]), True),
        (WeightedScalarization(use_output_constraints=False), False),
        (
            WeightedScalarization(
                additive_features=["beta"], use_output_constraints=False
            ),
            False,
        ),
    ],
)
def test_sobo_scalarization_output_constraints(scalarization, separates):
    domain = _domain_with_sigmoid_output()
    strategy = SoboStrategy.make(
        domain=domain, acquisition_function=qLogNEI(), scalarization=scalarization
    )
    strategy._experiments = pd.DataFrame(
        {
            "a": [0.1, 0.5, 0.9],
            "alpha": [0.2, 0.4, 0.6],
            "beta": [0.3, 0.5, 0.7],
            "gamma": [0.1, 0.5, 0.9],
            **{f"valid_{k}": [1] * 3 for k in ["alpha", "beta", "gamma"]},
        }
    )
    objective, constraints, _ = strategy._get_objective_and_constraints()
    assert isinstance(objective, GenericMCObjective)
    assert (constraints is not None) == separates

    # an absorbed constrained objective changes the value of the scalarization
    samples = torch.full((4, 3), 0.5, **tkwargs)
    samples[:, 2] = torch.tensor([0.0, 0.3, 0.7, 1.0], **tkwargs)
    values = objective(samples)
    assert (values.unique().numel() == 1) == separates


@pytest.mark.parametrize(
    "scalarization, expected",
    [
        (
            WeightedScalarization(
                weights={"alpha": 2.0}, additive_features=["alpha", "beta"]
            ),
            lambda a, b: 1 + 2 / 3 * a + 1 / 3 * b,
        ),
        (
            WeightedScalarization(weights={"alpha": 2.0}),
            lambda a, b: a ** (2 / 3) * b ** (1 / 3),
        ),
        (
            WeightedScalarization(weights={"alpha": 2.0}, additive_features=["beta"]),
            lambda a, b: a ** (2 / 3) * (1 + 1 / 3 * b),
        ),
    ],
)
def test_sobo_scalarization_weights(scalarization, expected):
    domain = Domain(
        inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
        outputs=Outputs(
            features=[
                ContinuousOutput(key="alpha", objective=MaximizeObjective()),
                ContinuousOutput(key="beta", objective=MaximizeObjective()),
            ]
        ),
    )
    strategy = SoboStrategy.make(domain=domain, scalarization=scalarization)
    strategy._experiments = pd.DataFrame(
        {
            "a": [0.1, 0.9],
            "alpha": [0.2, 0.6],
            "beta": [0.3, 0.7],
            "valid_alpha": [1, 1],
            "valid_beta": [1, 1],
        }
    )
    objective, _, _ = strategy._get_objective_and_constraints()
    samples = torch.tensor([[0.5, 0.2], [0.9, 0.4]], **tkwargs)
    torch.testing.assert_close(
        objective(samples), expected(samples[:, 0], samples[:, 1])
    )


@pytest.mark.parametrize("candidate_count", [1, 2])
def test_sobo_fully_combinatorial(candidate_count):
    benchmark = _CategoricalDiscreteHimmelblau()

    strategy = SoboStrategy.make(domain=benchmark.domain)

    experiments = benchmark.f(benchmark.domain.inputs.sample(10), return_complete=True)

    strategy.tell(experiments=experiments)
    strategy.ask(candidate_count=candidate_count)


@pytest.mark.parametrize(
    "outputs, acqf, expected_objective,",
    [
        (
            Outputs(
                features=[ContinuousOutput(key="alpha", objective=MaximizeObjective())],
            ),
            qEI(),
            GenericMCObjective,
        ),
        (
            Outputs(
                features=[
                    ContinuousOutput(
                        key="alpha",
                        objective=MaximizeSigmoidObjective(steepness=1, tp=1),
                    ),
                ],
            ),
            qEI(),
            GenericMCObjective,
        ),
        (
            Outputs(
                features=[
                    ContinuousOutput(
                        key="alpha",
                        objective=MaximizeSigmoidObjective(steepness=1, tp=1),
                    ),
                ],
            ),
            qLogPF(),
            IdentityMCObjective,
        ),
    ],
)
def test_sobo_get_objective(outputs, acqf, expected_objective):
    strategy_data = data_models.SoboStrategy(
        domain=Domain(
            inputs=Inputs(features=[ContinuousInput(key="a", bounds=(0, 1))]),
            outputs=outputs,
        ),
        acquisition_function=acqf,
    )
    experiments = pd.DataFrame({"a": [0.5], "alpha": [0.5], "valid_alpha": [1]})
    strategy = SoboStrategy(data_model=strategy_data)
    strategy._experiments = experiments
    obj, _, _ = strategy._get_objective_and_constraints()
    assert isinstance(obj, expected_objective)


def test_sobo_get_constrained_objective2():
    benchmark = DTLZ2(dim=6)
    experiments = benchmark.f(benchmark.domain.inputs.sample(5), return_complete=True)
    domain = benchmark.domain
    domain.outputs.get_by_key("f_1").objective = MaximizeSigmoidObjective(  # type: ignore
        tp=1.5,
        steepness=2.0,
    )
    strategy_data = data_models.SoboStrategy(
        domain=domain,
        acquisition_function=qLogEI(),
    )
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments=experiments)
    obj, _, _ = strategy._get_objective_and_constraints()
    assert isinstance(obj, GenericMCObjective)


def test_sobo_lsrbo():
    bench = Branin(locality_factor=0.5)
    experiments = bench.f(bench.domain.inputs.sample(3, seed=42), return_complete=True)
    # without lsr
    strategy_data = data_models.SoboStrategy(domain=bench.domain, seed=42)
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments)
    candidates = strategy.ask(1)
    candidates.loc[
        (
            (candidates.x_1 > experiments.loc[2, "x_1"] + 0.25)  # type: ignore
            | (candidates.x_1 < experiments.loc[2, "x_1"] - 0.25)  # type: ignore
        )
        & (
            (candidates.x_1 > experiments.loc[2, "x_2"] + 0.75)  # type: ignore
            | (candidates.x_1 < experiments.loc[2, "x_2"] - 0.75)  # type: ignore
        )
    ]
    # local search
    strategy_data = data_models.SoboStrategy(
        domain=bench.domain,
        seed=42,
        acquisition_optimizer=BotorchOptimizer(local_search_config=LSRBO(gamma=0)),
    )
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments)
    preds = strategy.predict(experiments)
    assert len(preds) == len(experiments)
    strategy.ask(1)
    np.allclose(candidates.loc[0, ["x_1", "x_2"]].tolist(), [-2.55276, 11.192913])  # type: ignore
    # global search
    strategy_data = data_models.SoboStrategy(
        domain=bench.domain,
        seed=42,
        acquisition_optimizer=BotorchOptimizer(local_search_config=LSRBO(gamma=500000)),
    )
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments)
    strategy.ask(1)
    np.allclose(candidates.loc[0, ["x_1", "x_2"]].tolist(), [-2.05276, 11.192913])  # type: ignore


def test_sobo_get_optimizer_options():
    domain = Domain(
        inputs=[  # type: ignore
            ContinuousInput(key="a", bounds=(0, 1)),
            ContinuousInput(key="b", bounds=(0, 1)),
        ],
        outputs=[ContinuousOutput(key="c")],  # type: ignore
    )
    strategy_data = data_models.SoboStrategy(
        domain=domain,
        acquisition_optimizer=BotorchOptimizer(maxiter=500, batch_limit=4),
    )
    strategy = SoboStrategy(data_model=strategy_data)
    assert strategy.acqf_optimizer._get_optimizer_options(strategy.domain) == {
        "maxiter": 500,
        "batch_limit": 4,
    }
    domain = Domain(
        inputs=[  # type: ignore
            ContinuousInput(key="a", bounds=(0, 1)),
            ContinuousInput(key="b", bounds=(0, 1)),
        ],
        outputs=[ContinuousOutput(key="c")],  # type: ignore
        constraints=[  # type: ignore
            NChooseKConstraint(
                features=["a", "b"],
                max_count=1,
                min_count=0,
                none_also_valid=True,
            ),
        ],
    )
    strategy_data = data_models.SoboStrategy(
        domain=domain,
        acquisition_optimizer=BotorchOptimizer(maxiter=500, batch_limit=4),
    )
    strategy = SoboStrategy(data_model=strategy_data)
    # NChooseK-only domain: pruning is applicable, so batch_limit is not forced to 1
    assert strategy.acqf_optimizer._get_optimizer_options(strategy.domain) == {
        "maxiter": 500,
        "batch_limit": 4,
    }


def test_sobo_interpoint():
    bench = Himmelblau()
    experiments = bench.f(bench.domain.inputs.sample(4), return_complete=True)
    domain = bench._domain
    domain.constraints.constraints.append(
        InterpointEqualityConstraint(features=["x_1"])
    )  # type: ignore
    strategy_data = data_models.SoboStrategy(domain=domain)
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments)
    strategy.ask(2)


# test_nchoosek_fulfilled_tensor moved to
# tests/bofire/strategies/test_nchoosek_pruning.py:TestPureHelpers
# (the helper now lives in _nchoosek_pruning.py rather than as a static
# method on BotorchStrategy).


def test_nchoosek_pruning_sobo():
    """End-to-end test: SOBO with NChooseK constraint produces valid candidates."""
    domain = Domain(
        inputs=[  # type: ignore
            ContinuousInput(key="x1", bounds=(0, 1)),
            ContinuousInput(key="x2", bounds=(0, 1)),
            ContinuousInput(key="x3", bounds=(0, 1)),
            ContinuousInput(key="x4", bounds=(0, 1)),
        ],
        outputs=[ContinuousOutput(key="y", objective=MaximizeObjective())],  # type: ignore
        constraints=[  # type: ignore
            NChooseKConstraint(
                features=["x1", "x2", "x3", "x4"],
                min_count=1,
                max_count=2,
                none_also_valid=False,
            ),
        ],
    )
    assert is_nchoosek_pruning_applicable(domain) is True

    # Generate some training data
    random_strategy = RandomStrategy(
        data_model=RandomStrategyDataModel(domain=domain),
    )
    experiments = random_strategy.ask(10)
    experiments["y"] = np.random.default_rng(42).standard_normal(10)
    experiments["valid_y"] = 1

    strategy_data = data_models.SoboStrategy(domain=domain)
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments)

    candidates = strategy.ask(1, raise_validation_error=False)

    # Check that NChooseK constraint is fulfilled
    nchoosek = domain.constraints.get(NChooseKConstraint)[0]
    assert isinstance(nchoosek, NChooseKConstraint)
    assert nchoosek.is_fulfilled(candidates[domain.inputs.get_keys()]).all()


def test_nchoosek_pruning_with_mixture_constraint():
    """End-to-end test: SOBO with NChooseK + linear equality (mixture) constraint.

    This tests the QP + local optimize_acqf pruning path.
    """
    from bofire.data_models.constraints.api import LinearEqualityConstraint

    domain = Domain(
        inputs=[  # type: ignore
            ContinuousInput(key="x1", bounds=(0, 1)),
            ContinuousInput(key="x2", bounds=(0, 1)),
            ContinuousInput(key="x3", bounds=(0, 1)),
            ContinuousInput(key="x4", bounds=(0, 1)),
        ],
        outputs=[ContinuousOutput(key="y", objective=MaximizeObjective())],  # type: ignore
        constraints=[  # type: ignore
            NChooseKConstraint(
                features=["x1", "x2", "x3", "x4"],
                min_count=1,
                max_count=2,
                none_also_valid=False,
            ),
            LinearEqualityConstraint(
                features=["x1", "x2", "x3", "x4"],
                coefficients=[1.0, 1.0, 1.0, 1.0],
                rhs=1.0,
            ),
        ],
    )
    assert is_nchoosek_pruning_applicable(domain) is True
    assert has_nchoosek_linear_overlap(domain) is True

    # Generate feasible training data (sum to 1, at most 2 active)
    rng = np.random.default_rng(42)
    experiments_list = []
    for _ in range(10):
        x = np.zeros(4)
        active = rng.choice(4, size=2, replace=False)
        vals = rng.dirichlet(np.ones(2))
        x[active] = vals
        experiments_list.append(x)

    experiments = pd.DataFrame(experiments_list, columns=["x1", "x2", "x3", "x4"])
    experiments["y"] = rng.standard_normal(10)
    experiments["valid_y"] = 1

    strategy_data = data_models.SoboStrategy(domain=domain)
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments)

    candidates = strategy.ask(1, raise_validation_error=False)

    # Check NChooseK constraint is fulfilled
    nchoosek = domain.constraints.get(NChooseKConstraint)[0]
    assert isinstance(nchoosek, NChooseKConstraint)
    assert nchoosek.is_fulfilled(candidates[domain.inputs.get_keys()]).all()

    # Check mixture constraint is approximately fulfilled (sum ≈ 1)
    input_keys = domain.inputs.get_keys()
    assert np.isclose(candidates[input_keys].sum(axis=1).values[0], 1.0, atol=1e-3)


def test_sobo_semicontinuous_through_pruning():
    """SOBO end-to-end on a domain with semi-continuous features
    (allow_zero=True with positive lower bound). Every returned
    coordinate must lie in `{0} ∪ [lb, ub]`.
    """
    from bofire.data_models.features.api import ContinuousInput, ContinuousOutput
    from bofire.data_models.objectives.api import MaximizeObjective

    lb = 0.2
    ub = 1.0
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key=f"x{i + 1}", bounds=(lb, ub), allow_zero=True)
            for i in range(3)
        ],
        outputs=[ContinuousOutput(key="y", objective=MaximizeObjective())],
    )

    random_strategy = RandomStrategy(
        data_model=RandomStrategyDataModel(domain=domain),
    )
    experiments = random_strategy.ask(8)
    experiments["y"] = np.random.default_rng(0).standard_normal(8)
    experiments["valid_y"] = 1

    strategy_data = data_models.SoboStrategy(domain=domain)
    strategy = SoboStrategy(data_model=strategy_data)
    strategy.tell(experiments)
    candidates = strategy.ask(1, raise_validation_error=False)

    for key in domain.inputs.get_keys():
        v = float(candidates[key].iloc[0])
        assert v == pytest.approx(0.0, abs=1e-3) or (
            lb - 1e-3 <= v <= ub + 1e-3
        ), f"{key}={v} fell into the semi-continuity gap (0, {lb})"


def test_sobo_nchoosek_positive_lower_bound_mixture():
    keys = [f"x{i}" for i in range(4)]
    domain = Domain.from_lists(
        inputs=[
            ContinuousInput(key=key, bounds=(0.05, 1), allow_zero=True) for key in keys
        ],
        outputs=[ContinuousOutput(key="y", objective=MaximizeObjective())],
        constraints=[
            NChooseKConstraint(
                features=keys, min_count=3, max_count=3, none_also_valid=False
            ),
            LinearEqualityConstraint(features=keys, coefficients=[1] * 4, rhs=1),
        ],
    )
    experiments = pd.DataFrame(
        [
            [0.0, 0.2, 0.3, 0.5],
            [0.2, 0.0, 0.3, 0.5],
            [0.2, 0.3, 0.0, 0.5],
            [0.2, 0.3, 0.5, 0.0],
            [0.0, 0.4, 0.4, 0.2],
            [0.4, 0.0, 0.2, 0.4],
        ],
        columns=keys,
    )
    experiments["y"] = experiments[keys].to_numpy() @ np.arange(4)
    experiments["valid_y"] = 1
    strategy = SoboStrategy(data_model=data_models.SoboStrategy(domain=domain, seed=0))
    strategy.tell(experiments)
    candidates = strategy.ask(1)
    domain.validate_candidates(candidates, only_inputs=True, tol=1e-5)
    assert ((candidates[keys] > 1e-5).sum(axis=1) == 3).all()
