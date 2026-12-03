# Native SDK and JSON command line

Extract the archive matching your OS and CPU. It contains the ready native SDK
library, `include/tfp.h`, `include/tfp_version.h`, complete license notices, the
`tfp-run` CLI, and its C source example. The inference runtime needs no source
build. Compile your own C/C++/Zig/Go/Rust application normally if you use the C
ABI; Windows includes the matching MSVC import library.

## Native Rust wrapper (shared-library packages)

Shared-library packages (`glibc` Linux, macOS, Windows) include the `rust`
directory as the `tfp-native-client` crate. It has no external crate
dependencies and builds only the ownership wrapper, linking the supplied dynamic
library. Put that library on the application's loader path (beside the
executable on Windows; use your application RPATH or `LD_LIBRARY_PATH` /
`DYLD_LIBRARY_PATH` on Linux/macOS). For static Linux `musl` packages (which
ship `lib/libtfp_sdk.a` only), use the `tfp-sdk` crate directly from source or
link `libtfp_sdk.a` via the C ABI.

```rust
use tfp_native_client::{Model, Point};
let mut model = Model::open(&model_bytes)?;
// Or verify an external integrity receipt with Model::load(&model_bytes, &trusted_receipt)?;
let answer = model.predict_json(br#"[{"reading":1.5}]"#, Point::Default)?;
// answer.as_ref() is the SDK's owned UTF-8 JSON; no output copy is required.
```

`info`, `predict_columns` (serialized TPC1/TPC2 column packets), `predict_arrays`
(serialized TPC1/TPC2 input -> TPA1 output), and `fork` use the same ownership
rules. Returned buffers survive model destruction and free themselves when
dropped. A model can move between threads; calls through one model are exclusive.

## Packaged JSON CLI (`tfp-run`)

Run the packaged CLI from any working directory with a single `.tfpb` model:

```sh
./tfp_runtime/bin/tfp-run model.tfpb rows.json
./tfp_runtime/bin/tfp-run model.tfpb --info
./tfp_runtime/bin/tfp-run model.tfpb rows.json --point median
```

To also verify a `tfp-bundle/1` index or `tfp-bundle-v1` integrity receipt
against the model bytes, pass `--receipt bundle.json` (or the legacy positional
form `tfp-run model.tfpb bundle.json rows.json`):

```sh
./tfp_runtime/bin/tfp-run model.tfpb rows.json --receipt bundle.json
./tfp_runtime/bin/tfp-run model.tfpb --info --receipt bundle.json
```

On Windows, use `tfp-run.exe` (keep its SDK DLL beside the executable). On Linux
and macOS shared-library packages, keep the extracted `bin` and `lib`
directories together; static `musl` packages ship a self-contained static
`tfp-run`. `rows.json` is a JSON array of row objects keyed by raw column name:
scalar values for numeric, categorical, and datetime inputs, and numeric arrays
for vector or hosted-text embedding inputs (models with hosted text encoding
require the corresponding `<text_col>__emb` vector whenever a non-blank text
value is supplied). Answers and model information are UTF-8 JSON on standard
output; errors go to standard error. Exit codes are `0` for success, `1` for
runtime validation errors, and `2` for command/file errors. Mean/median
selection follows the model's supported numeric task policy.

The CLI uses the same model reader, embedded CRC32 check, serving contract,
`tfp-datetime/1` rules, typed labels, event score, and prediction arithmetic as
the language SDKs. When an optional receipt is supplied, the SHA-256 digest
detects file damage against that receipt; trust the receipt's source, as a
digest alone does not authenticate a producer.

## C ABI integration (`include/tfp.h`)

Include `tfp.h` and open a model with `tfp_open` (single `.tfpb`, verifies
embedded CRC32 and serving contract) or `tfp_create` (when verifying an external
receipt):
- **Shared packages** (`glibc` Linux, macOS, Windows): link `libtfp_sdk`
  (`-ltfp_sdk` on Linux/macOS, `tfp_sdk.lib` with MSVC) and arrange for the
  shared library to be on your application's loader path.
- **Static Linux `musl` packages** (`x86_64-unknown-linux-musl`,
  `aarch64-unknown-linux-musl`): link `lib/libtfp_sdk.a` statically with musl
  libc and an unwinder (for example, `zig cc -target x86_64-linux-musl -static
  -Iinclude app.c lib/libtfp_sdk.a -lunwind -o app`, `zig build-exe app.zig
  -target x86_64-linux-musl -Iinclude lib/libtfp_sdk.a -lc -lunwind`, or
  `musl-gcc -static -Iinclude app.c lib/libtfp_sdk.a -lgcc_eh -o app`). No
  runtime shared library or `LD_LIBRARY_PATH` is required.

`examples/tfp_run.c` is a complete small C integration example. Inputs are
borrowed; returned `TfpBuffer` outputs belong to the SDK and must be freed once
with `tfp_buffer_free`. Destroy each session once with `tfp_destroy`. Each
handle requires exclusive access; use `tfp_fork` for independent scratch across
threads. `tfp_predict_columns` and `tfp_predict_arrays` accept serialized
TPC1/TPC2 column packets (not raw C array pointers).

The SDK does not impose a universal model file or expanded-weight memory budget.
The integrator chooses models and concurrency for the deployment's available
memory. Receipt and request bounds remain 64 KiB and 4 MiB, with 4,096 rows and
1,048,576 cells per request. Check the platform and ABI floor of your target
before deploying.
