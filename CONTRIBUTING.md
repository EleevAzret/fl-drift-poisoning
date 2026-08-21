# Contributing

Changes that can alter scientific results must include a test and a protocol note. In particular,
do not modify seeds, splits, preprocessing, event timing, model initialization, feature definitions,
or metric denominators without incrementing `schema_version` and documenting the resulting break
in comparability.

`configs/experiment.yaml` and `configs/training.yaml` describe a frozen protocol. The validator
rejects model, optimizer, loss, event, threshold, role, or reporting values that the implementation
cannot honor. A contribution must not add descriptive configuration fields without either using
them in execution or validating them as immutable protocol constants.

Before submitting a change, run:

```bash
ruff check .
ruff format --check .
pytest
python -m build
```

Generated data and artifacts must not be committed. Reportable releases should be reviewed for
dataset licensing, author metadata, configuration hashes, and agreement between code, manuscript,
and archived results.
