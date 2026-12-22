# Contributing

Contributions to BoFire are highly welcome!

## Pull Requests

Pull requests are highly welcome:

1. Create a fork from main.
2. Add or adapt unit tests according to your change.
3. Add doc-strings and update the documentation. You might consider contributing to the tutorials section.
4. Make sure that the GitHub pipelines passes.


## Development Environment

We recommend an editable installation. After cloning the repository via
```
git clone https://github.com/experimental-design/bofire.git
```
and cd `bofire`, you can proceed with
```
pip install -e ".[all]"
```
Afterwards, you can check that the tests are successful via
```
pytest tests/
```

## Coding Style
We use [Ruff](https://docs.astral.sh/ruff/) for linting, sorting and formatting of our code.
Our doc-strings are in [Google-style](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html).

For the data models in `bofire/data_models/` there is one additional rule: the
description of a field belongs in `Field(description=...)`, not in an `Attributes:`
block of the class doc-string. BoFire is configured entirely through these models, so
they are the API surface for users and for LLM agents alike — and only
`Field(description=...)` ends up in `model_json_schema()`, which is what an agent reads.
The class doc-string says what the model does, how it behaves and what a sensible value
looks like. Compare it with a sibling only where the two are genuinely easy to confuse
and the names do not reveal the difference. Describe only what a caller can set or
observe — internals such as the naming scheme of generated columns do not belong in a
doc-string, since nobody can address them; state the consequence instead. An
`Examples:` block is encouraged on the
concrete types, but it is optional, is not executed by the test suite, and should set
only the fields a caller actually needs. Write it as a Google `Examples:` section with
`>>>` rather than a reStructuredText `Example::` literal block, since the doc-string is
copied verbatim into the schema description.

A field shared by every subclass is declared once, on the base class: redeclaring it in
a subclass silently drops the inherited description. For an empty container default,
prefer `Field(default=[])` over `default_factory`: pydantic deep-copies defaults, and
only the literal form appears in the JSON schema.

```python
class NChooseKConstraint(IntrapointConstraint):
    """NChooseK constraint that defines how many ingredients are allowed in a formulation.

    Bounds the *count* of active features rather than a weighted sum of their values,
    which is what distinguishes it from `LinearInequalityConstraint`.
    """

    type: Literal["NChooseKConstraint"] = "NChooseKConstraint"
    min_count: int = Field(
        description="Minimal number of non-zero/active feature values.",
    )
```

`tests/bofire/data_models/test_documentation.py` enforces this. It carries an allowlist
of the fields and classes that predate the convention, which may only shrink — the
remaining packages are being migrated one pull request at a time. If you touch a model
that is still on the allowlist, please document it and remove its entries.

In our CI/CD pipeline we check if contributions are compliant to Ruff.
To make contributors' lives easier, we have pre-commit hooks for Ruff configured in the versions corresponding to the pipeline. They can be installed via

```
pip install pre-commit
pre-commit install
```
in you local project root folder, if you want to use `pre-commit`.

## Type checks

We make heavy use of [Pydantic](https://docs.pydantic.dev/) to enforce type checks during runtime. Further, we use [ty](https://docs.astral.sh/ty/) for static type checking. We enforce ty type checks in our CI/CD pipeline.

## Validation

Data models are built from untrusted input — deserialized JSON, user code — so they validate themselves via Pydantic. Three conventions:

**Validation must work without optional extras.** `bofire.data_models` has to import and validate on the base dependencies alone; a CI job installs `pip install "." pytest` and runs `pytest tests/bofire/data_models`. A validator that reaches into rdkit, torch or entmoot fails there with an import error rather than a `ValidationError`. Call sites rarely make this visible — a method that only looks like it reports a width may generate descriptors — so prefer accessors that answer from stored fields over ones that compute.

**Ask each compatibility question once.** Where a subsystem has a natural validation entry point, let it ask all of the questions and raise `ValueError` naming the offending key. Code downstream takes the validated object and does not re-check.

**Use `assert` only for invariants, never for user errors.** `raise ValueError` for anything a user can cause; reserve `assert` for facts an earlier validation has already established. Asserts are stripped under `python -O`, so one must never be the only thing between a user and a wrong answer.

## Deprecations and breaking changes

Users store data models — domains above all — and load them again months later, often with a newer BoFire. A change to a data model therefore has two audiences: code that constructs the model in Python, and data that was serialized by an earlier release. Treat them separately.

**Deprecate before you remove.** Following our [versioning](./README.md#versioning), a deprecated class or argument keeps working with a `DeprecationWarning` for at least one release and is removed at the earliest in the next breaking release. Record the deprecation under `### Deprecated` in the [changelog](./CHANGELOG.md), naming the replacement, and the removal as `**Breaking**` under `### Changed`. Use pydantic's own markers, so that the deprecation also reaches `model_json_schema()` and type checkers (this needs pydantic 2.8 or newer):

- a class: decorate it with `@deprecated("Use X instead.")` from `typing_extensions`. It warns when the class is constructed or loaded, also nested in a domain, and is marked deprecated in the schema.
- a field that keeps its meaning for now: `Field(deprecated="Use x instead.")` marks it in the schema and warns when it is read.
- a renamed or removed argument: accept the old name in a `@model_validator(mode="before")` that warns and converts it, for the deprecation period only. The schema migrations below do not cover this, because constructing a model sets the current version, so nothing is upgraded. `AliasChoices` would accept the old name silently, so nobody would learn to switch.

**Version the serialized form.** Every model a `Domain` can contain — features, objectives, constraints, their conditions and descriptors, and the containers — derives from `VersionedModel` and stores a `schema_version`; `tests/bofire/data_models/serialization/test_schema_versions.py` enforces this for every model reachable from `Domain`, so a new submodel has to derive from it too. Constructing a model sets the current version, `SCHEMA_VERSION` in `bofire/data_models/base.py`. Loaded data without a version was written before versioning and counts as version 0; data of an older version is upgraded on load, and data of a newer version is rejected with a request to upgrade BoFire.

`extra="forbid"` stays: an unknown field is a typo or a removed option, and silently dropping it would run an experiment with settings nobody asked for.

When you rename, remove or reinterpret a field, or rename a type, of a versioned model:

1. Freeze the current dumps first: `python -m tests.bofire.data_models.serialization.freeze_schema_dumps` writes `tests/bofire/data_models/serialization/schema_dumps/v<SCHEMA_VERSION>/`. Never edit the dumps of an existing version.
2. Increase `SCHEMA_VERSION` by one.
3. Override `migrate_schema` on the class that changed. It receives the serialized data of one version and returns it in the shape of the next; delegate to `super()` first, so that changes of a base class reach its subclasses. Clients may send current data without a version, so data that already has the new shape must pass through unchanged. A renamed `type` is rewritten in the migration of the model that contains it, since pydantic picks the class by its `type` before any of the class's validators run. Renaming `none_also_valid` to `allow_all_zero` in version 2, for example, would read:

    ```python
    class NChooseKConstraint(IntrapointConstraint):
        @classmethod
        def migrate_schema(cls, data: dict, from_version: int) -> dict:
            data = super().migrate_schema(data, from_version)
            if from_version == 1 and "none_also_valid" in data:
                data["allow_all_zero"] = data.pop("none_also_valid")
            return data
    ```

4. If old data cannot be upgraded faithfully — a weight that no longer exists, bounds that are now invalid — raise a `ValueError` from `migrate_schema` that says what to change, rather than guessing.
5. Every frozen version is loaded by `test_schema_versions.py`. Where your migration changes a dump, compare it with its expected upgraded form there, and describe the change as `**Breaking**` in the changelog if old data no longer loads unchanged.

Migrations stay in the code base; the Python deprecation shims are removed with the deprecated argument.

## Tests

If you add new functionality, make sure that it is tested properly and that it does not break existing code. Our tests run in our CI/CD pipeline. The test coverage is hidden from our Readme because it is not a very robust metric. However, you can find it in the outputs of our test-CI/CD-pipeline. See [example](https://github.com/experimental-design/bofire/actions/runs/13699899620/job/38310818934#step:5:795.).

## Documentation

We use [Quarto](https://quarto.org/) and [Quartodoc](https://github.com/machow/quartodoc) deploy our documentation to https://experimental-design.github.io/bofire/. Thereby, an API description is extracted from the doc-strings. Additionally, we have tutorials and getting-started-sections. To build the documentation locally, install Quarto and Quartodoc and run

```
quartodoc build
quarto render
```

Optionally, you can use the environment variable `SMOKE_TEST=1` if you just want a test build. Otherwise, some benchmarks will take some time until they finish.

## License

By contributing you agree that your contributions will be licensed under the same [BSD 3-Clause License](./LICENSE) as BoFire.
