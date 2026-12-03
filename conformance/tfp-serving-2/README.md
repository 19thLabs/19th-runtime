# tfp-serving/2 reader conformance set

The shared test set for every reader of `tfp-serving/2` / `tfp-runtime-0.7` public model files: SDK 0.7.0 (Rust core, Python, JS/WASM) here, and hosted verifier's Go `tfpengine` and download reader . This folder is the source of truth; other repos keep byte copies.

Everything is synthetic: random weights on made-up columns, made-up request rows. No table data, no customer rows.

- **SHA256SUMS sha256:** `cddcf1a52524ebd64919e3720241bdae4e019de5646b2b7144b52ba978e52fca`
- **Provenance:** Generated upstream from synthetic random-weight fixtures and verified by `SHA256SUMS`.
- **Datetime vectors:** [`../datetime/`](../datetime/) (see below)

## How hosted verifier consumes it

1. Copy this folder byte for byte to `control_plane/internal/tfpengine/testdata/serving2/` (every file listed in `SHA256SUMS`, plus `SHA256SUMS`, `producer.json` and this README if you like; the README is not in `SHA256SUMS`).
2. In the Go tests, assert `sha256(SHA256SUMS) == cddcf1a52524ebd64919e3720241bdae4e019de5646b2b7144b52ba978e52fca`, then check every line of `SHA256SUMS` against the copied files. This is the same pattern as G1/G2.
3. For the Go port of tfp-datetime/1, also copy `../datetime/tfp_datetime_v1_extra.json` next to your G1 copy and assert its sha256 from `../datetime/SHA256SUMS` (`92ace43d9bd4cd6648020ca46b8d0c33d5fda6b6f405387857b618d81f86d301`).
4. When this set is regenerated, the sha changes, and every copy updates in the same change.

The `modeldownload` tests can read the same copy.

## Cases

| case | task | rows | request errors | load mutations | rows needing spec rule | covers |
|---|---|---|---|---|---|---|
| `binary_datetime_event` | binary, event output, boolean typed labels; v3.1 fold all, 2 nets | 24 | 10 | 22 | 3, 4, 5, 13, 14, 16, 23 | HOUR parts, `%Y-%m-%d`, `Z`/zero offsets, NA tokens, today/NOW, years 0000/0001/9999, numbers and booleans in a date cell, `PRO`, ` basic `, true/false text in a number column |
| `multiclass_datetime_iso` | multiclass; v2, 1 net | 12 | 10 | 22 | 1, 2, 10 | ISO path (`formats: []`), `.1234567`, `t`, double space, levels `red` and `Red` (so `RED` is unseen), a number in a categorical |
| `regression_datetime_median` | regression, `point: median`, range80 1.3; v3.1 fold on, 2 nets | 10 | 8 | 21 | none | `%d/%m/%Y`, 29/02 vs 31/02, 1900 |
| `ordinal_integer_grades` | ordinal 1/2/4/7, integer labels, T = 1.4; v3.1 fold on, 2 nets | 14 | 12 | 27 | 3, 10 | typed grade, `%Y-%m-%d %H:%M` |
| `count_log1p_qmean` | count, log1p_qmean, range80 0.87; v3, 2 nets | 16 | 6 | 15 | 4, 12 | mean from quantiles, p_zero clip |
| `count_raw_clamp` | count, raw, range80 1.25; v3.1 fold all, 1 net | 14 | 4 | 15 | 2, 8 | negative quantiles clamped, floor/ceil, interior p_zero |
| `multilabel_temperatures` | 4 labels, per-label temperatures; v3.1 fold all, 2 nets | 16 | 10 | 30 | 4, 12 | 0.5 threshold, date input |
| `ranking_groups` | ranking with group and candidate; v3.1 fold on, 1 net | 10 | 24 | 30 | 0, 1, 2, 3, 4, 7, 8 | groups of 5, 2 and 1; `7` and `"7"` are one group; `" q2 "` is `q2`; refused group/candidate values |

Row numbers are 0-based positions in `rows.json` (also `index.json` `rows_needing_input_rule`).

## Files per case

| file | what it is |
|---|---|
| `model.tfpb` | the public `tfp-serving/2` file (reference exporter `export_public_model`) |
| `bundle.json` | SDK receipt: `{"format":"tfp-bundle-v1","runtime_api":"tfp-runtime-0.7","model":{file,format,bytes,sha256}}` |
| `interface.json` | the export request (hosted verifier `InferenceInterface` fields: task, output_kind, input_columns, effective_inputs, classes, positive_class_index, values, target_columns, group/candidate) |
| `rows.json` | typed JSON request rows (null, number, boolean and string kept apart). **Primary.** |
| `rows.csv` | the same rows as text for CSV readers (null becomes empty, JSON types are lost) |
| `expected.json` | reference answers per row, plus `constants` (`levels`, `range80_scale`, `values`, `labels`) |
| `errors.json` | requests that must fail: each is one row, sent alone |
| `load_errors.json` | header mutations every reader must refuse at load |
| `producer/private.tfpb` | the private 8-bit file `model.tfpb` was projected from |

`index.json` lists every case with its file sha256s; `producer.json` records the reference exporter commit, recipe and source hashes.

## expected.json

Each row has `datetime_status` (per date column: `valid`, `missing`, `invalid`), `unseen` (per categorical column), `input_rule_columns`, `needs_input_rule`, and the answer fields of its task, in the reference reader's terms:

| task | fields |
|---|---|
| binary, multiclass | `probabilities` (f32 values), `label_index` (into `serving.classes`) |
| ordinal | as above, plus `expected_grade`, `grade_index` (into `serving.classes`; the typed grade is that class's label) |
| regression | `mean`, `median`, `q9`, `range80`, `prediction_mean`, `prediction_median`, `quantiles_available` |
| count | as regression, plus `p_zero`; `range80` holds whole numbers |
| multilabel | `probabilities`, `positive` (`p >= 0.5` in f32) |
| ranking | `score`, `rank` (1 = highest in its group, ties keep input order), `group`, `candidate` (canonical text) |

`invalid` and `missing` date cells read as missing (median fill plus indicators). Rows within 1e-4 of a discrete boundary (class tie, ordinal midpoint, the 0.5 threshold, a ranking tie, a whole-number range80 edge) were dropped at generation, so discrete answers agree exactly in every reader.

**Tolerance.** Discrete fields must match exactly: `label_index`, `grade_index`, `positive`, `rank`, `group`, `candidate`, count `range80`, `datetime_status`, `unseen`. Floats: `|a - b| <= 1e-6 + 1e-6 * |ref|`. hosted verifier's Go engine may keep its documented float tolerance (`5e-5 + 2e-5 * |ref|`); discrete answers must still be exact.

## The spec rule input rule

The expected answers use the input rule of `DECISIONS.md` spec rule: a categorical value finds the level with its exact canonical text, else the one level equal to it ignoring ASCII letter case and surrounding spaces (when two levels fold together, only exact text finds either); a number column reads the texts `true`/`false` (any case) as 1/0.

Rows whose answer depends on that rule have `needs_input_rule: true`; `input_rule_columns` names the cells that read differently. For ranking, one such row marks its whole group, because ranks span the group. **A reader without the rule sends every row and compares only rows with `needs_input_rule: false`.** The generator checks both directions against the reference vendored 0.5.13 reader, which has no such rule: every unmarked row answers the same there, and every row with `input_rule_columns` answers differently.

## errors.json

Each entry is `{id, column, rows, error}`; `rows` is a one-row request that must fail as a whole.

| `error` | meaning | SDK message |
|---|---|---|
| `DATETIME_TIMEZONE_UNSUPPORTED` | a non-zero numeric offset in a date cell | `DATETIME_TIMEZONE_UNSUPPORTED: <column>: numeric-offset datetime strings are not preserved; supply UTC datetime values` |
| `RANKING_METADATA_MISSING` | ranking group or candidate absent, null, blank or non-scalar | `RANKING_METADATA_MISSING: <column>: ranking rows need a nonblank scalar group value` |
| `ABSENT_INPUT` | an input column is absent | unchanged: `absent required input: <column>` |
| `NON_SCALAR` | a cell is a list or object | unchanged: `cells must be scalar` |

`ABSENT_INPUT` and `NON_SCALAR` are categories, not message prefixes; each surface keeps its own message.

## load_errors.json

Each entry is `{id, target, ops, source, exporter}`, in the form of G2's mutations. Apply it to `model.tfpb`:

1. Parse the JSON header (`u32` length at byte 8, header at byte 16).
2. Apply `ops` in order. A `path` starts at the header root; strings are object keys, integers are list indices. `set` replaces or adds the last key; `delete` removes it.
3. Set `data_crc32` to the CRC-32 of the data bytes (unchanged), re-encode the header as compact JSON, put the data at the next multiple of 64 bytes after `16 + header length`, with zero padding, and write version 1, the new header length and the new data offset.

Every reader must refuse every mutation. `target` says where the change is: `serving` (inside `manifest.serving`) or `manifest` (the fitted fields). `exporter` records what the reference public exporter does with the mutated file, checked at generation: `refuses` it, `rederives` the field from the export request (so the exporter never emits it), or `passes` it (only readers that apply hosted verifier's stricter `tasks.go` checks catch it).

## Regenerating and checking

The committed bytes are the source of truth. A regeneration is a deliberate change.

```sh
PY=<python 3.12 with numpy 2.5.3; with --reference exporter also pydantic 2.13.5>
$PY -I packages/table-runtime/conformance/make_serving2_conformance.py --check
$PY -I packages/table-runtime/conformance/make_serving2_conformance.py --check --reference exporter <reference exporter checkout>
$PY -I packages/table-runtime/conformance/make_serving2_conformance.py --reference exporter <reference exporter checkout>   # rewrite in place
```

- `--check` alone (CI, `check.yml`) recomputes everything except the models from the committed `model.tfpb` files. It uses the tool's `tools/table_fast_path/tfp/predict.py` and the committed datetime rules.
  - Float products can differ in the last bit between NumPy/BLAS builds. So a recomputed `expected.json` that agrees with the committed one within the float tolerance keeps the committed bytes, and the run prints the largest gap. Every discrete answer, status and flag must still be exact.
  - Every other file, `index.json` and `SHA256SUMS` must then match byte for byte.
- `--exact` also requires byte-identical answers, which needs the same NumPy build as the committer. On one machine, two runs give identical bytes.
- `--check --reference exporter` rebuilds the models too (reference exporter `9056e96b`, recipe oracle-0.5.13). It also runs the cross-checks against the reference vendored reader and exporter.

## Datetime vectors (`../datetime/`)

| file | what it is |
|---|---|
| `tfp_datetime_v1_vectors.json` | G1: the reference tfp-datetime/1 vectors, byte copy, sha256 `aa5866f3a59fcc39ce4ff59ac1d575f2062585cc3ec176d82cf054970cc6616a` |
| `public_model_contract_datetime_v1.json` | G2: the reference binary datetime model contract, byte copy, sha256 `45c9ca9dcb8287ffaf3fb758e7509e0d50965bd552805d7fda51f0dd02f1a5d8` |
| `datetime_v1.py` | the reference `toolbox/oracle/datetime_v1.py`, byte copy: the admission rules the reference applies |
| `tfp_datetime_v1_extra.json` | SDK-side vectors beyond G1, same case shape: 625 cells (curated cells times 9 formats, plus fuzz cells) |
| `SOURCES.json`, `SHA256SUMS` | where the copies come from (reference exporter `9056e96b`), and the sha list |

G1 and G2 stay reference exporter-owned and byte-identical; the generator refuses to run if their sha256 changes. The extra file holds the cases G1 does not cover, among them the **six microsecond-rounding cells** listed in `micros_rounding`: on the strptime path with `%f`, microseconds must become seconds with one correct rounding, as Python's `timedelta.total_seconds()` does. `double_rounded_seconds` is what `float(us) / 1e6` gives instead; it differs by one unit in the last place for dates before about 1685 or after about 2255. The ISO path keeps NumPy's `float(int64) / 1e6`.
