# 19th Runtime

Run 19th models locally in your application. 19th compiles examples of a structured decision into a single `.tfpb` file (**~500 KB–5 MB**) in seconds, with frontier tabular accuracy and **microsecond CPU inference**—no GPUs, no Python runtime, and no network calls. Inputs stay local and your app can work offline.

[Download the runtime](https://github.com/19thLabs/19th-runtime/releases) · [Runtimes & SDK docs](https://www.19th.com/docs/runtimes) · [19th documentation](https://www.19th.com/docs) · [Hosted prediction API](https://www.19th.com/docs/inference) · [19th.com](https://www.19th.com/)

## Supported platforms

- **Browser and Node.js** — JavaScript or TypeScript via WebAssembly.
- **iOS** — Swift integration through an XCFramework.
- **Android** — Android library packaged as an AAR.
- **Linux, macOS, and Windows** — Python, Rust, or the C API for C, C++, Zig, and Go (shared `glibc` and static `musl` Linux builds).

## What is a `.tfpb` file?

- **Data-only binary (no code execution)** — Parsed by a memory-safe, ~1 MB Rust core with integrity checksums (nothing like Python `pickle`).
- **Preprocessing bundled with weights** — Column schema, numeric scaling, category lookups, date parsing, and missing-value handling live alongside the quantized 8-bit weights, eliminating training-serving skew across languages.
- **No raw training rows stored** — Contains only learned weights and summary schema/encoding tables (plus the compact text reader for `in_file` text models).

## Model capabilities

### Model inputs

- **Tabular data** — Use numbers, categories, and dates together in a row. A plan name, account age, and signup date can all be inputs to the same model.
- **Text, image, and audio vectors** — Bring fixed-length numeric embeddings from your own pipeline for images, audio, text, or other unstructured data (passed as a vector column or transparently split across per-coordinate scalar columns with partial-missing support). Use the same encoder at training and prediction time.
- **Raw text** — Train directly on descriptions, reviews, or messages with `text_columns: "in_file"`, which runs from raw text inside the `.tfpb` file, fully offline. With `text_columns: "hosted"`, [hosted predictions](https://www.19th.com/docs/inference) take raw text; locally, pass each column's `<column>__emb` vector (see `tfp-run model.tfpb --info`). See the [Runtimes & SDK docs](https://www.19th.com/docs/runtimes) for details.

### Prediction types

- **Classification** — Predict a yes-or-no outcome (binary), one of several categories (multiclass), an ordered level (ordinal), or several labels at once (multilabel).
- **Regression** — Estimate a numeric value, such as a delivery time, or up to 16 correlated numeric targets in a single multi-target regression model. Use **count regression** for an expected count, such as the number of arrivals.
- **Ranking** — Score and order candidates within a group, such as results for one search.
- **Forecasting** — Use regression or count regression to predict a future value from information available today, such as next week’s orders from recent sales.
- **Epistemic uncertainty** — Multi-member ensembles automatically emit zero-cost `epistemic_std` alongside predictions (in probability space for classification and target space for regression) with no model format change.

### Interpretability, gradients, and offline decision analysis

- **Per-row explanations and analytical gradients** — Compute local feature attributions (`tfp_explain` / `explain`) and analytical reverse-mode input gradients (`tfp_grad` / `grad`, including compact `columns` + `format="matrix"` mode and multi-threaded Python `Model.grad`) across numeric and split-column vector inputs.
- **Offline Python SDK workflows (`v0.17.3`)** — Run global signed drivers with feature grouping and regime conditioning (`explain_global` with `feature_groups` and `condition_on`), gradient sensitivity (`explain_sensitivity`, `evaluate_point_sensitivity`), uncertainty-safe counterfactual recourse (`recourse`), conditional regime playbooks (`regime_playbook`), epistemic confidence PDPs and active-learning acquisition scoring (`confidence_pdp`, `acquisition_radar`), multi-objective Pareto frontiers (`pareto_map`), and error-slice or cohort/model-version diffs (`explain_errors`, `explain_diff`) completely offline.

## Try a prediction

Extract the [native runtime](https://github.com/19thLabs/19th-runtime/releases) and the [sample files](examples/first-prediction.zip?raw=true) into the same directory. The sample includes a model and one input row with a plan, a reading, and a signup date.

Run this command from the directory containing `tfp_runtime` and `first-prediction`.

```sh
./tfp_runtime/bin/tfp-run first-prediction/model.tfpb first-prediction/rows.json
```

The model predicts **`true`** with a probability of about **62%**. Look for `label` and `event_probability` in the first prediction.

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
.\tfp_runtime\bin\tfp-run.exe first-prediction\model.tfpb first-prediction\rows.json
```

</details>

## Use your model

Download your trained model from 19th and inspect its input columns before writing your first row. [Train and download a model](https://www.19th.com/docs#from-a-table-to-a-prediction)

```sh
./tfp_runtime/bin/tfp-run model.tfpb --info
```

Put one object per row in a JSON array, using the model’s column names as keys. Run `tfp-run` with the paths to your model and your rows file. [Native SDK guide](https://github.com/19thLabs/19th-runtime/blob/main/sdk/native/README.md#packaged-json-cli-tfp-run)

## Embed the runtime

Native targets include Linux on x86-64 and ARM64, macOS on Apple silicon, and Windows on x86-64. Linux supports shared libraries with `glibc` and static linking with `musl`.

- **Python** — Prebuilt wheels for Linux, macOS, and Windows with automatic bundled-library lookup (`predict`, `explain`, multi-threaded `grad`, `explain_global`, `explain_sensitivity`, `evaluate_point_sensitivity`, `recourse`, `regime_playbook`, `confidence_pdp`, `acquisition_radar`, `pareto_map`, `explain_errors`, and `explain_diff`). [Releases](https://github.com/19thLabs/19th-runtime/releases) · [Python snippets](https://www.19th.com/docs/runtimes)
- **Browser and Node.js (WASM)** — Zero-dependency WebAssembly package for client-side and server-side JS/TS (`model.predict`, `model.explain`, and `model.grad`). [Releases](https://github.com/19thLabs/19th-runtime/releases) · [JavaScript snippets](https://www.19th.com/docs/runtimes)
- **iOS and Android** — Prebuilt Swift XCFramework and Android AAR packages for on-device inference. [Releases](https://github.com/19thLabs/19th-runtime/releases) · [Platform table](https://www.19th.com/docs/runtimes)
- **Rust** — Open the model bytes with `tfp_sdk::Session::open(&model_bytes)`. Keep the session and call `predict_json`, `explain_json`, or `grad_json` for each batch of rows. [Rust SDK](https://github.com/19thLabs/19th-runtime/tree/main/sdk/core)
- **C, C++, Zig, and Go** — Use `tfp_open` to open a session, `tfp_predict` to score rows, `tfp_explain` for per-row feature attributions, and `tfp_grad` for analytical input gradients. The CLI source shows the complete lifecycle, including how to free the result. [C example](https://github.com/19thLabs/19th-runtime/blob/main/sdk/native/tfp_run.c) · [Public header](https://github.com/19thLabs/19th-runtime/blob/main/sdk/include/tfp.h)
- **Static Linux builds** — Link the `musl` archive with your target’s libc and unwinder. [Native linking guide](https://github.com/19thLabs/19th-runtime/blob/main/sdk/native/README.md) · [Zig link example](https://github.com/19thLabs/19th-runtime/blob/main/examples/zig_smoke.zig)

<details>
<summary><strong>Build from source and run the tests</strong></summary>

On macOS and Linux, build `tfp-run` from the repository root with Rust 1.83 or later and a C11 compiler.

```sh
cargo build --manifest-path sdk/core/Cargo.toml --release --locked

cc -std=c11 -O2 -Isdk/include sdk/native/tfp_run.c \
  -Lsdk/core/target/release -ltfp_sdk \
  -Wl,-rpath,"$PWD/sdk/core/target/release" -o tfp-run
```

The Cargo command writes `libtfp_sdk.dylib` on macOS or `libtfp_sdk.so` on Linux to `sdk/core/target/release/`. On Windows the same Cargo command produces `tfp_sdk.dll`. On x86-64, build with Rust 1.89 or later to enable AVX-512 acceleration on supported CPUs.

For a static Linux archive, choose `x86_64-unknown-linux-musl` or `aarch64-unknown-linux-musl`.

```sh
target=x86_64-unknown-linux-musl
rustup target add "$target"
cargo rustc --manifest-path sdk/core/Cargo.toml --lib --crate-type staticlib \
  --target "$target" --release --locked
```

Run the inference core and SDK tests from the repository root.

```sh
cargo test --manifest-path source/runtimes/rust/Cargo.toml --locked
cargo test --manifest-path sdk/core/Cargo.toml --locked
```

</details>

## License

[Apache License 2.0](https://github.com/19thLabs/19th-runtime/blob/main/LICENSE) · [Third-party notices](https://github.com/19thLabs/19th-runtime/blob/main/THIRD_PARTY_NOTICES.txt)
