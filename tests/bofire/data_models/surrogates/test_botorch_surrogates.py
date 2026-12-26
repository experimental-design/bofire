import pytest

from bofire.data_models.descriptor_generators.api import Fingerprints
from bofire.data_models.domain.api import Domain, EngineeredFeatures, Inputs, Outputs
from bofire.data_models.encodings.api import (
    DescriptorEncoding,
    OneHotEncoding,
    OrdinalEncoding,
)
from bofire.data_models.features.api import (
    CategoricalInput,
    CategoricalTaskInput,
    ContinuousInput,
    ContinuousOutput,
    DiscreteInput,
    WeightedSumFeature,
)
from bofire.data_models.features.descriptors import Descriptors
from bofire.data_models.kernels.api import ScaleKernel, TanimotoKernel
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.strategies.api import SoboStrategy
from bofire.data_models.surrogates.api import (
    BotorchSurrogates,
    MultiTaskGPSurrogate,
    RandomForestSurrogate,
    SelectionSurrogate,
    SingleTaskGPSurrogate,
)


def _outputs(key: str = "y") -> Outputs:
    return Outputs(features=[ContinuousOutput(key=key, objective=MaximizeObjective())])


def test_check_compability_allows_wider_surrogate_and_opt_settings():
    outputs = _outputs()
    domain = Domain(
        inputs=Inputs(
            features=[
                ContinuousInput(
                    key="x",
                    bounds=(0, 1),
                    stepsize=0.25,
                    local_relative_bounds=[0.2, 0.2],
                    unit="mol/l",
                    context="domain context",
                ),
                DiscreteInput(key="d", values=[1.0, 4.0], rtol=1e-5),
                CategoricalInput(
                    key="c",
                    categories=["a", "b", "c"],
                    allowed=[True, True, False],
                ),
            ]
        ),
        outputs=outputs,
    )
    surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(
            features=[
                ContinuousInput(key="x", bounds=(0, 10)),
                DiscreteInput(key="d", values=[1.0, 2.0, 4.0, 8.0]),
                CategoricalInput(
                    key="c",
                    categories=["a", "b", "c"],
                    allowed=[True, True, True],
                ),
            ]
        ),
        outputs=outputs,
        categorical_encodings={"c": OneHotEncoding()},
    )
    strategy = SoboStrategy(
        domain=domain,
        surrogate_specs=BotorchSurrogates(surrogates=[surrogate]),
    )
    assert strategy.surrogate_specs.surrogates[0] == surrogate


def test_check_compability_allows_task_input_differences():
    outputs = _outputs()
    domain_inputs = Inputs(
        features=[
            ContinuousInput(key="x", bounds=(0, 1)),
            CategoricalTaskInput(
                key="task",
                categories=["exp", "sim"],
                fidelities=[0, 1],
                allowed=[True, False],
            ),
        ]
    )
    surrogate = MultiTaskGPSurrogate(
        inputs=Inputs(
            features=[
                ContinuousInput(key="x", bounds=(0, 5)),
                CategoricalTaskInput(
                    key="task",
                    categories=["exp", "sim"],
                    fidelities=[0, 0],
                    allowed=[True, True],
                ),
            ]
        ),
        outputs=outputs,
    )
    BotorchSurrogates(surrogates=[surrogate])._check_compability(domain_inputs, outputs)


def test_check_compability_descriptors_only_checks_used_columns():
    outputs = _outputs()
    surrogate_cat = CategoricalInput(
        key="solvent",
        categories=["water", "ethanol"],
        descriptors=Descriptors(
            columns={"logP": [-1.4, -0.3], "MW": [18.0, 46.0]},
            structure=["O", "CCO"],
        ),
    )

    # OneHotEncoding ignores descriptors completely.
    onehot_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(features=[surrogate_cat]),
        outputs=outputs,
        categorical_encodings={"solvent": OneHotEncoding()},
    )
    domain_no_desc = Inputs(
        features=[CategoricalInput(key="solvent", categories=["water", "ethanol"])]
    )
    BotorchSurrogates(surrogates=[onehot_surrogate])._check_compability(
        domain_no_desc, outputs
    )

    # DescriptorEncoding(columns=["logP"]) ignores unused column "MW" and structure.
    desc_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(features=[surrogate_cat]),
        outputs=outputs,
        categorical_encodings={"solvent": DescriptorEncoding(columns=["logP"])},
    )
    domain_matching_col = Inputs(
        features=[
            CategoricalInput(
                key="solvent",
                categories=["water", "ethanol"],
                descriptors=Descriptors(
                    columns={"logP": [-1.4, -0.3], "MW": [99.0, 99.0]}
                ),
            )
        ]
    )
    BotorchSurrogates(surrogates=[desc_surrogate])._check_compability(
        domain_matching_col, outputs
    )

    # Fingerprint encoding ignores static columns when structure matches.
    fp_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(features=[surrogate_cat]),
        outputs=outputs,
        categorical_encodings={
            "solvent": DescriptorEncoding(columns=[], generators=[Fingerprints()])
        },
    )
    domain_matching_structure = Inputs(
        features=[
            CategoricalInput(
                key="solvent",
                categories=["water", "ethanol"],
                descriptors=Descriptors(
                    columns={"logP": [0.0, 0.0]},
                    structure=["O", "CCO"],
                ),
            )
        ]
    )
    BotorchSurrogates(surrogates=[fp_surrogate])._check_compability(
        domain_matching_structure, outputs
    )


def test_check_compability_weighted_sum_and_tanimoto_and_selection():
    outputs = _outputs()
    comp1_surrogate = ContinuousInput(
        key="c1",
        bounds=(0, 1),
        descriptors=Descriptors(columns={"logP": [-0.3], "MW": [46.0]}),
    )
    comp2_surrogate = ContinuousInput(
        key="c2",
        bounds=(0, 1),
        descriptors=Descriptors(columns={"logP": [-1.4], "MW": [18.0]}),
    )
    comp1_domain = ContinuousInput(
        key="c1",
        bounds=(0, 1),
        descriptors=Descriptors(columns={"logP": [-0.3], "MW": [99.0]}),
    )
    comp2_domain = ContinuousInput(
        key="c2",
        bounds=(0, 1),
        descriptors=Descriptors(columns={"logP": [-1.4], "MW": [77.0]}),
    )
    ws_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(features=[comp1_surrogate, comp2_surrogate]),
        outputs=outputs,
        engineered_features=EngineeredFeatures(
            features=[
                WeightedSumFeature(key="ws", features=["c1", "c2"], columns=["logP"])
            ]
        ),
    )
    BotorchSurrogates(surrogates=[ws_surrogate])._check_compability(
        Inputs(features=[comp1_domain, comp2_domain]), outputs
    )
    comp1_bad = ContinuousInput(
        key="c1",
        bounds=(0, 1),
        descriptors=Descriptors(columns={"logP": [9.9], "MW": [46.0]}),
    )
    with pytest.raises(ValueError, match="c1.*descriptor column 'logP' differs"):
        BotorchSurrogates(surrogates=[ws_surrogate])._check_compability(
            Inputs(features=[comp1_bad, comp2_domain]), outputs
        )

    # SelectionSurrogate inspects descriptor specs across its options.
    mol_surrogate = CategoricalInput(
        key="mol",
        categories=["water", "ethanol"],
        descriptors=Descriptors(
            columns={"logP": [-1.4, -0.3]},
            structure=["O", "CCO"],
        ),
    )
    mol_domain_bad_structure = CategoricalInput(
        key="mol",
        categories=["water", "ethanol"],
        descriptors=Descriptors(
            columns={"logP": [-1.4, -0.3]},
            structure=["O", "CC"],
        ),
    )
    selection = SelectionSurrogate(
        inputs=Inputs(features=[mol_surrogate]),
        outputs=outputs,
        options=[
            SingleTaskGPSurrogate.tanimoto(Inputs(features=[mol_surrogate]), outputs),
            RandomForestSurrogate(
                inputs=Inputs(features=[mol_surrogate]),
                outputs=outputs,
                categorical_encodings={"mol": OrdinalEncoding()},
            ),
        ],
    )
    with pytest.raises(ValueError, match="mol.*descriptor structure differs"):
        BotorchSurrogates(surrogates=[selection])._check_compability(
            Inputs(features=[mol_domain_bad_structure]), outputs
        )

    # TanimotoKernel directly on SingleTaskGPSurrogate checks structure too.
    tanimoto_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(features=[mol_surrogate]),
        outputs=outputs,
        categorical_encodings={"mol": OrdinalEncoding()},
        kernel=ScaleKernel(
            base_kernel=TanimotoKernel(
                features=["mol"],
                fingerprints=DescriptorEncoding(
                    columns=[], generators=[Fingerprints()]
                ),
            )
        ),
    )
    with pytest.raises(ValueError, match="mol.*descriptor structure differs"):
        BotorchSurrogates(surrogates=[tanimoto_surrogate])._check_compability(
            Inputs(features=[mol_domain_bad_structure]), outputs
        )


def test_check_compability_allow_zero():
    outputs = _outputs()
    domain_semi = Inputs(
        features=[ContinuousInput(key="x", bounds=(1.0, 10.0), allow_zero=True)]
    )

    # Surrogate trained on (0, 10) covers 0 as well as [1, 10].
    wide_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(features=[ContinuousInput(key="x", bounds=(0.0, 10.0))]),
        outputs=outputs,
    )
    BotorchSurrogates(surrogates=[wide_surrogate])._check_compability(
        domain_semi, outputs
    )

    # Surrogate trained on (1, 10) without allow_zero does not cover 0.
    narrow_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(features=[ContinuousInput(key="x", bounds=(1.0, 10.0))]),
        outputs=outputs,
    )
    with pytest.raises(ValueError, match="x.*allow_zero differs"):
        BotorchSurrogates(surrogates=[narrow_surrogate])._check_compability(
            domain_semi, outputs
        )

    # Semi-continuous surrogate accepts a zero-pinned domain feature (NChooseK deactivation).
    semi_surrogate = SingleTaskGPSurrogate(
        inputs=Inputs(
            features=[ContinuousInput(key="x", bounds=(1.0, 10.0), allow_zero=True)]
        ),
        outputs=outputs,
    )
    zero_pinned_domain = Inputs(features=[ContinuousInput(key="x", bounds=(0.0, 0.0))])
    BotorchSurrogates(surrogates=[semi_surrogate])._check_compability(
        zero_pinned_domain, outputs
    )

    # Non-semi-continuous surrogate without zero in bounds still rejects zero-pinned domain.
    with pytest.raises(ValueError, match="x.*bounds differ"):
        BotorchSurrogates(surrogates=[narrow_surrogate])._check_compability(
            zero_pinned_domain, outputs
        )


def test_check_compability_errors_name_difference():
    outputs = _outputs()

    # Narrower surrogate bounds
    s_bounds = SingleTaskGPSurrogate(
        inputs=Inputs(features=[ContinuousInput(key="x", bounds=(0, 1))]),
        outputs=outputs,
    )
    with pytest.raises(ValueError, match="x.*bounds differ"):
        BotorchSurrogates(surrogates=[s_bounds])._check_compability(
            Inputs(features=[ContinuousInput(key="x", bounds=(0, 10))]), outputs
        )

    # Different feature type
    with pytest.raises(ValueError, match="x.*types differ"):
        BotorchSurrogates(surrogates=[s_bounds])._check_compability(
            Inputs(features=[DiscreteInput(key="x", values=[0.0, 1.0])]), outputs
        )

    # Discrete values not covered
    s_discrete = SingleTaskGPSurrogate(
        inputs=Inputs(features=[DiscreteInput(key="d", values=[1.0, 2.0])]),
        outputs=outputs,
    )
    with pytest.raises(ValueError, match="d.*values differ"):
        BotorchSurrogates(surrogates=[s_discrete])._check_compability(
            Inputs(features=[DiscreteInput(key="d", values=[1.0, 2.0, 4.0])]), outputs
        )

    # Different categorical order / categories
    s_cat = SingleTaskGPSurrogate(
        inputs=Inputs(features=[CategoricalInput(key="c", categories=["a", "b"])]),
        outputs=outputs,
    )
    with pytest.raises(ValueError, match="c.*categories differ"):
        BotorchSurrogates(surrogates=[s_cat])._check_compability(
            Inputs(features=[CategoricalInput(key="c", categories=["b", "a"])]),
            outputs,
        )

    # Missing / differing descriptor column
    s_desc = SingleTaskGPSurrogate(
        inputs=Inputs(
            features=[
                CategoricalInput(
                    key="c",
                    categories=["a", "b"],
                    descriptors=Descriptors(columns={"logP": [1.0, 2.0]}),
                )
            ]
        ),
        outputs=outputs,
        categorical_encodings={"c": DescriptorEncoding(columns=["logP"])},
    )
    with pytest.raises(ValueError, match="c.*descriptors differ"):
        BotorchSurrogates(surrogates=[s_desc])._check_compability(
            Inputs(features=[CategoricalInput(key="c", categories=["a", "b"])]),
            outputs,
        )
    with pytest.raises(ValueError, match="c.*descriptor column 'logP' missing"):
        BotorchSurrogates(surrogates=[s_desc])._check_compability(
            Inputs(
                features=[
                    CategoricalInput(
                        key="c",
                        categories=["a", "b"],
                        descriptors=Descriptors(columns={"MW": [1.0, 2.0]}),
                    )
                ]
            ),
            outputs,
        )
    with pytest.raises(ValueError, match="c.*descriptor column 'logP' differs"):
        BotorchSurrogates(surrogates=[s_desc])._check_compability(
            Inputs(
                features=[
                    CategoricalInput(
                        key="c",
                        categories=["a", "b"],
                        descriptors=Descriptors(columns={"logP": [1.0, 3.0]}),
                    )
                ]
            ),
            outputs,
        )
