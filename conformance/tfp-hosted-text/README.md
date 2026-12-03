# Hosted-text reader conformance set (tool 0.11.12 `text_encoder` files, SDK 0.13.1)

The shared test set for every reader of a hosted-text file: SDK 0.13.1 here (Rust core, Python), and hosted verifier's Go
readers. This folder is the source of truth; other repos keep byte copies (as for `../tfp-serving-4/`). Everything is
synthetic: random weights on made-up columns, made-up rows and vectors.

- **Provenance:** Generated upstream from synthetic random-weight fixtures and verified by `SHA256SUMS`.
- **SHA256SUMS** lists every file but this README; a regeneration changes it, and every copy updates together.

## The rule (hosted-text refusal rule)

A hosted-text field is a raw embedding field `<col>__emb` whose `encoder` carries the six-key 0.11.12 descriptor
(`name`, `revision`, `instruction`, `pooling`, `max_tokens`, `reduce`), or one the public contract lists as a hosted
text input (below). When a request row sends a value in the raw text column `<col>` (not null, NaN, absent or blank
after Python `str.strip`; a number counts) and the field's vector is missing (the column left out, the row without the
cell, null or ""), the whole request is refused with

    TEXT_VECTOR_MISSING: This model reads <col> through its text vectors (<col>__emb, <D> numbers). Send the text through the hosted prediction API, or get the vectors from the encode endpoint and pass them as <col>__emb.

(`errors.json` `message` holds the text after `TEXT_VECTOR_MISSING: `; the Rust and Python SDK errors are
`TEXT_VECTOR_MISSING: <message>`; the tool's `predict.py` raises `VectorContractError` with that code and message).
The check runs before any cell is parsed. A row with neither the text nor the vector reads the field as missing (its
missing flag); a row with its vector answers as usual. Customer vectors (no encoder, or the three-key form) keep the
0.11.12 rule: absent = missing.

## The public contract 

The contract lists the raw text column `desc` as the input (kind `text`) where the file has `desc__emb`; its policy is
the text policy plus `text_encoding`:

    {"name": "desc", "accepted_types": ["string", "number", "boolean"], "absent": "error", "null": "as_missing",
     "invalid": "as_missing", "text_encoding": {"field": "desc__emb", "dimension": 256, "encoder": {...six keys...}}}

`vector_fields` keeps `desc__emb` under its own name with the same encoder. Readers bind a request's `desc__emb` to the
field (download callers send the vectors under the field's name), read `desc` only for the rule above, and refuse at
load any other `text_encoding` (wrong field, dimension or encoder, extra keys, on another input) (`load_errors.json`).

## Case

| case | task | rows | covers |
|---|---|---|---|
| `v5_binary_hosted_text` | binary, 2 networks, 8-bit, tfp-runtime-0.12 | 24 | `desc` / `desc__emb` (D 256, six-key encoder) beside a number, a category and a date; rows with text and vector, the vector alone (some with a number as the text), or neither (text null, blank or absent; vector null, "" or absent) |

## Files

| file | what it is |
|---|---|
| `model.tfpb` | the public `tfp-serving/4` file (`tfp-model-v5`) with the hosted text contract |
| `bundle.json` | the receipt (`tfp-bundle-v1`, `runtime_api` `tfp-runtime-0.12`) |
| `rows.json` | typed request rows (every one answers) |
| `expected.json` | per row `probabilities` + `label_index`, `unseen`, `datetime_invalid` (as `../tfp-serving-4/`) |
| `errors.json` | requests that must fail, each sent alone: `error` is the code the message must contain (`TEXT_VECTOR_MISSING`, `VECTOR_*`, `DATETIME_TIMEZONE_UNSUPPORTED`) or `absent` / `invalid` (any refusal); the five `TEXT_VECTOR_MISSING` entries add `message`, the exact text |
| `load_errors.json` | header edits every reader must refuse at load (`{op, path, value}`, applied as in `../tfp-serving-4/`): the serving/4 ones and 13 on the hosted text input |

Answers must agree within 1e-5 relative to max(1, |expected|) (1e-3 for 8-bit reads with int16 activations, as
`../tfp-serving-4/`); labels and diagnostics exactly. `diagnostics.absent_columns` is `["desc__emb"]` for `rows.json`
(some rows leave the cell out).
