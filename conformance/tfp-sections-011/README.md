# tfp-runtime-0.11 sections conformance set (tool 0.11.7 file sections)

The shared test set for every reader of `tfp-serving/4` files under `tfp-runtime-0.11`: `tfp-model-v5` files carrying
the optional file sections of tool 0.11.7, the rate trees (`rate_trees`, `tfp-rate-trees/1`) and the pattern sections
(`rate_patterns`, its key kind `pattern`); see the `.tfpb` container format specification "The rate-trees section" and "Pattern
sections", and the serving contract specification. Everything is synthetic: the table tool's rate-trees parity fixture
(`tools/table_fast_path/runtimes/quant/fixtures/rate_trees.json`), a rebuilt binary file, and pattern sections with
made-up counts over that file's own columns.

- **Provenance:** Generated upstream from synthetic random-weight fixtures and verified by `SHA256SUMS`.
- **SHA256SUMS** lists every file but this README.
- **Readers:** the SDK runs it in Rust (`sdk/core/tests/sections_011.rs`) and Python
  (`sdk/python/tests/test_sections_011.py`); compare with 1e-5 relative to max(1, |value|), discrete answers exact.

## Cases

| case | task | rows | covers |
|---|---|---|---|
| `v5_rate_trees_multiclass` | multiclass, 8-bit | 50 | rate trees on a 4-class file: one-hot and number splits, multiclass leaves, the log-probability blend |
| `v5_rate_trees_regression` | regression, 8-bit | 40 | rate trees on a log1p regression file: mean and quantiles moved together, range80 |
| `v5_sections_binary` | binary, 2 networks, 8-bit | 60 | rate trees, then two pattern sections over the file's own columns: trees in the leftovers form at key_bits 32 (a category and a number by edges), the mean form at key_bits 64 (exact numbers, q100) |

Each case's `load_errors.json` adds, beside the tfp-serving/4 mutations: the file under `tfp-runtime-0.10`, a section
array missing or of the wrong dtype, the rate trees without their arrays, and (pattern sections) a section column that
is not a fitted input.
