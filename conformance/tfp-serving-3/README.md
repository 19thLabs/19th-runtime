# tfp-serving/3 reader conformance set (tool 0.7.0 embedding columns)

The shared test set for every reader of `tfp-serving/3` / `tfp-runtime-0.8` model files: SDK 0.8.0 here (Rust core,
Python, JS/WASM), and hosted verifier's Go readers. This folder is the source of truth; other repos keep byte copies (as for
`../tfp-serving-2/`). Everything is synthetic: random weights on made-up columns, made-up rows and vectors.

- **Provenance:** Generated upstream from synthetic random-weight fixtures and verified by `SHA256SUMS`.
- **SHA256SUMS** lists every file but this README; a regeneration changes it, and every copy updates together.

## Cases

| case | task | rows | covers |
|---|---|---|---|
| `binary_vector_only` | binary, 2 networks, 8-bit | 16 | one embedding (D 8, encoder, fingerprint); arrays, JSON strings, base64 with and without `base64:`, null, "" |
| `multiclass_mixed_pair` | multiclass, 2 networks, float | 12 | a number and a category beside two embeddings (D 6) and their pair; one side missing makes the pair missing |
| `regression_vector` | regression with quantiles, 1 network, 8-bit | 10 | D 16 beside a number with a missing indicator |
| `ordinal_vector` | ordinal 1/2/5, temperature, 2 networks, float | 8 | D 4; fewer than 8 observed rows, so drift is null |

## Files per case

| file | what it is |
|---|---|
| `model.tfpb` | the public `tfp-serving/3` file |
| `bundle.json` | the receipt (`tfp-bundle-v1`, `runtime_api` `tfp-runtime-0.8`) |
| `rows.json` | typed request rows |
| `expected.json` | per row: `probabilities` + `label_index` (classes; ordinal adds `expected_grade`, `grade_index`) or `mean`, `median`, `q9`, `range80`; `vector_missing` per raw field; and `drift` per raw field for the whole request (`diagnostics.vector_drift`) |
| `errors.json` | requests that must fail, each sent alone; `error` is the `tfp-vec-v1` code the message must contain (`scope: vector`), or `invalid` (`scope: serving`, any refusal). SDK 0.13.1 / tool 0.11.12 dropped the two `absent` cases: an embedding column left out reads as missing, as null (the serving contract specification) |
| `load_errors.json` | header edits every reader must refuse at load (`{op, path, value}`, applied as in `../tfp-serving-2/`) |

Answers must agree within 1e-6; `label_index`, `grade_index`, `vector_missing` and `drift` exactly.
