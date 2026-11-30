# chaiNNer-C native program (Windows, Win32 + Vulkan)

The Windows interface of chaiNNer-C, built as `chaiNNer.exe`: a native C++20 node editor that implements the chaiNNer workflow without Electron. Linux keeps the Electron interface in `src/`; both run the same backend.

- **Lightweight startup & authoring**:
  - Opens directly into a usable empty current-format (migration 47) canvas without launching Python processes or allocating unused hidden tool windows.
  - Loads `<exe_dir>/resources/editor/node-catalog.json` once asynchronously off the UI thread (`Backend: Offline | Catalog: N nodes (offline)`) and launches the backend on demand on **Run** (`F5`/`Ctrl+R`) or **Chain > Start / Restart Backend**.
  - Native modeless **Add Node** palette (`Shift+A`, `Ctrl+K`, **Edit > Add Node**, or right-click empty canvas) and typed **Node Inspector** (`I`, **Edit > Node Inspector**, or double-click a node) created lazily on first use, plus semantic port drag-wiring, edge click/delete (`Del`/`Backspace`), lock (`L`), disable (`D`), undo/redo (`Ctrl+Z`/`Ctrl+Y`), and context menus on nodes/edges.
- **Docked zoomable image preview**:
  - Stays collapsed until preview metadata arrives (auto-opens unless deliberately hidden, without waiting on an image before fetching) or when explicitly toggled via **View > Show / Hide Preview Pane** (`P`).
  - Integrates lazy handle-v1 fetches (`set_user_hidden`, off-UI `/preview/release` on clear/stop/document switch), keeps lower-res previews visible while upgrading tiers, and displays original Node ID, true source dimensions, actual displayed texture dimensions when different, and resolution/upgrade reasons.
  - Supports pointer-anchored wheel zoom, click-drag panning, draggable split resize, **Fit** (`Shift+F`), **1:1 Actual Pixels** (`1`), output switching (`[`/`]`), backdrop cycling (`B`), and auto-follow / pinned node targeting.
- **Dedicated Vulkan render owner (`RenderWorker`) & nonblocking FIFO `.chn` I/O (`FileWorker`)**:
  - A single `VulkanRenderer` runs exclusively on its owner thread using finite-timeout `present_frame_ex`, latest-scene retention across transient `RetryNeeded` with event-driven backoff, shared-flag shutdown cancellation (no UI blocking or Vulkan calls on UI), and bounded 1-slot `FrameScene` + preview texture mailboxes.
  - Khronos-compliant WSI swapchain/semaphore retirement: with `VK_KHR/EXT_swapchain_maintenance1`, tracks all enqueued present fences (including `OUT_OF_DATE` and `SURFACE_LOST`) and waits on all past enqueued present fences during normal shutdown; on unextended Vulkan 1.1 fallback, retires earlier generations only after a newer generation completes a graphics fence for a submission that waited on re-acquiring a previously successfully presented image, coalescing rapid resize storms without inferring safety from hitting a cap. On unextended Vulkan 1.1 drivers only, final shutdown falls back to `vkDeviceWaitIdle` as a traditional driver-idle compatibility compromise (explicitly not a formal present-fence proof). The Win32 HWND message pump stays active until `SurfaceReleased`.
  - Nonblocking FIFO `.chn` open/save preserves unknown fields, original `version`/`migration`, explicit pending `Save As` identity, symbolic links via `cn::files::write_atomic`, UI-level durable save acknowledgements (deferred close/transitions wait until every queued save result is acknowledged with zero failures), and view-only protection for unsafe legacy/future formats.

## Controls

- **File**: `Ctrl+N` New, `Ctrl+O` Open, `Ctrl+E` Synthetic CPU Example, `Ctrl+S` Save, `Ctrl+Shift+S` Save As
- **Authoring**: `Shift+A` / `Ctrl+K` / right-click empty canvas = Add Node; `I` / double-click node = Node Inspector; drag ports to connect/rewire; click edge + `Del` = disconnect; `L` Lock; `D` Disable; `Ctrl+Z` / `Ctrl+Y` Undo/Redo
- **Canvas**: Drag empty canvas or middle-drag / `Space`+drag to pan, wheel to zoom, `F` Fit Graph, `Ctrl+0` Reset Zoom
- **Preview**: `P` Show/Hide pane, wheel inside preview to zoom at cursor, drag inside preview to pan, `Shift+F` Fit, `1` Actual Pixels (1:1), `[` / `]` switch outputs, `B` cycle backdrop
- **Execution**: `F5` / `Ctrl+R` Run (auto-starts the backend from cold idle), `F6` Pause/Resume, `F7` / `Esc` Stop

## Build (Windows, pinned LLVM 23.1.2 + Vulkan SDK 1.4.328.1)

From the repository root:

```powershell
& '.\native\app\BuildApp.ps1' -Configuration Release
```

Default build output under git-ignored `native\build-app\`:
- `native\build-app\chaiNNer.exe` - the program

Optional window-less test executable (`EXCLUDE_FROM_ALL`, CPU-only, links no Vulkan library):

```powershell
cmake --build '.\native\build-app' --target chainner_app_tests
```

The product version is `CHAINNER_APP_VERSION` in `src/core/app_version.hpp`.

## Release layout

The Windows release zip (`native/tools/build_release.py`, `native/MAINTAINING.md` section 8) holds, beside `chaiNNer.exe` (paths are relative to the program's folder; nothing is read from the working directory, parent folders, environment, PATH or a per-user cache):

```text
chaiNNer.exe
chaiNNer-cli.cmd                    # the command-line launcher
LICENSE
portable                            # empty: the install is portable
release-files.txt                   # the entries the release owns, for the updater
resources/app/README.txt            # only so that installed Electron releases accept the zip as an update
resources/editor/node-catalog.json  # the node catalog (with embedded runSemantics)
resources/fonts/                    # Open Sans, Roboto Mono, Noto Emoji + licenses
resources/graphics/swiftshader/     # vk_swiftshader_icd.json and the x86-64 vk_swiftshader.dll
resources/notices/                  # third-party notices
resources/locales/                  # locale JSON bundles
resources/src/                      # backend/src + the native binaries
```

The zip carries no Python. The program writes these next to `chaiNNer.exe`:

```text
python/python/                      # CPython, downloaded at the first backend start and repaired when unusable
backend-storage/                    # the backend's storage folder (FFmpeg, models, engines)
logs/                               # app.log and backend-child.log (Help > Open logs folder), both kept across starts; a second instance running at the same time writes backend-child-2.log
settings.json                       # the editor's settings
```

With `--storage-dir <dir>`, `backend-storage`, `logs` and `settings.json` are kept in `<dir>` instead (`python` stays beside the program).

## Command line

```text
chaiNNer.exe [chain.chn] [options]
chaiNNer.exe run <chain.chn> [--override <inputs.json>] [--storage-dir <dir>]
```

- `[path.chn]` or `--open <path.chn>` - open a `.chn` file asynchronously on startup (keeps an empty graph and shows the error on failure)
- `--empty` - start with an empty chain (default)
- `--example` - open the built-in 5-node Synthetic CPU Example (`Range -> Math -> Create Gradient -> Gaussian Blur -> View Image`)
- `--storage-dir <dir>` - override the folder of backend storage, logs and settings
- `--no-backend` - prevent unsolicited backend probing/start (explicit `Run` and `Chain > Start / Restart Backend` remain available)
- `--help` / `-h` - show the usage

`run` executes a chain without a window and prints its progress to the console. `--override <inputs.json>` replaces input values of the chain. The exit code is 0 on success and 1 on any failure; Ctrl+C or a closed console stops the run and the backend. `chaiNNer-cli.cmd run <chain.chn>` starts it through the launcher. `run` refuses `--open`, `--example`, `--empty` and `--no-backend`. `--remoteBackend`, `--refresh` and `--devtools` (options of the Electron version) are refused in every form with a message that they are not available in this version; the program then exits with code 1.

## Python at the first start

When the backend starts and `python\python\python.exe` is missing or does not start, the program downloads the Python archive, checks its SHA-256 and unpacks it. The version and SHA-256 are read at build time from `native/python-stack.lock.txt`. Leftovers of a setup that was cut off are removed at the next start. The dependency manager installs PyTorch, ONNX Runtime, NCNN or TensorRT afterwards.

## Updates

The program checks for a new release at start (the setting "Check for Update on Start-up") and on **Help > Check for Updates**. It downloads the release zip, applies the rules of the updater of installed Electron versions and swaps it in with that updater's PowerShell installer script, unchanged. `tools/embed_installer_scripts.py` regenerates the embedded copy (`src/update/installer_scripts.inc`) from `src/main/updater.ts`; the `update` test mode fails when the two differ. An install in a folder the user cannot write to cannot be updated.

A damaged `settings.json` is moved aside as `settings.json.invalid-<UTC time>`, and the program starts with defaults.

## Local bundle with Python (try-outs)

`native/tools/stage_experimental_bundle.py` stages a bundle that includes the Python runtime, from explicit inputs, into an absent or empty directory (never imports the backend, runs `pip`, touches a GPU, modifies non-empty output directories, or copies user settings, media, or distributions outside the resolved CPU closure):

```powershell
$py = '.\native\.venv\Scripts\python.exe'
$args = @(
  '-B', '.\native\tools\stage_experimental_bundle.py',
  '--gui-build-dir', '.\native\build-app',
  '--python-donor', '.\native\runtime\cpython-3.14.8',
  '--stock-runtime-dir', '<path-to-stock-Windows-runtime>',
  '--native-bin-dir', '.\backend\src',
  '--catalog', '<path-to-offline-node-catalog-with-runSemantics.json>',
  '--output', '.\out\bundle'
)

# 1. Read-only preflight validation (writes nothing)
& $py @args --validate-only

# 2. Atomic stage into a fresh absent or empty output folder
#    (pass --example-chn <path> to supply an explicit Gradient to PNG.chn instead of synthesizing one;
#     pass --gui-exe <path> instead of --gui-build-dir to point directly at a built .exe)
& $py @args

# 3. Independent read-only post-stage verification
& $py -B .\native\tools\stage_experimental_bundle.py --verify-bundle '.\out\bundle'
```

Supply a stock Windows x86-64 runtime directory with `vk_swiftshader_icd.json`, `vk_swiftshader.dll`, and `LICENSES.chromium.html` together at its root. The software graphics pair retains the donor's bytes. The ZIP contains the complete original HTML, whose size and SHA-256 are also in the bundle manifest. The verifier checks the older version 1 and version 2 bundle layouts, the software graphics files required from version 2 onward, and the Unicode license notices (`LICENSE-UNICODE` and `LICENSE-UNICODE-3`) required in current version 3 bundles.

## Tests (`chainner_app_tests.exe`)

Run `native\build-app\chainner_app_tests.exe <mode> ...`. No mode opens a window; `run` starts a real backend.

- `document INPUT OUTPUT` - opens a `.chn`, replays a command-driven move (`first node -> (93.5, 73.75)`), checks undo, selection and redo against the saved state, and saves atomically, preserving the viewport.
- `settings NEW_WORK_DIR` - the settings load, including a damaged `settings.json` moved aside.
- `log NEW_WORK_DIR` - `app.log` and its lines.
- `cli CHAIN NEW_WORK_DIR` - the command-line forms, and a run's chain, override and settings failures refused before the backend starts.
- `interface` - window-less decisions of the interface: menu labels with their access keys in any language, the node-list failure alert, the invalid-character hint, the install folder a save refuses.
- `update [ELECTRON_SOURCE_ROOT]` - the update's rules, staging and records, in temporary folders. With the root of an Electron source tree, it also checks that the embedded installer scripts equal that tree's `src/main/updater.ts`.
- `python-setup [ARCHIVE UNPACKED_COPY]` - the Python archive reader and setup, with no network. With the archive and a copy of it unpacked by another tool, it also unpacks the real archive and compares files and sizes.
- `filter-library REPOSITORY_ROOT` - the filter library's model on the backend's recorded replies (`backend/tests/data/filters_api`), malformed replies, and the library, placement and manage-view logic. With `CHAINNER_TESTS_NODE_LISTS` set to a folder of `/nodes` replies (`*.nodes.json`), it also times the parse of each into the editor catalog (median of 10).
- `chain-meaning CATALOG OUT_DIR [--settings FILE] CHAIN...` - writes `<chain>.native.json` per chain file into `OUT_DIR`: the load (migrations, checksum, view-only state), the graph after the editor's projection with its open warnings, the run request with the package settings of the settings file `FILE` (with its load in `settings.native.json`; default settings without one), and the file a save of the unchanged chain writes. `CATALOG` is a `/nodes` reply with embedded `runSemantics`. It checks nothing; it is a record for comparing with the Electron interface.
- `chain-revalidation OFFLINE_CATALOG LIVE_CATALOG OUT_DIR CHAIN...` - the same for a chain opened with the offline catalog alone and checked again when the live catalog replaces it.
- `chain-clipboard CATALOG OUT_DIR CLIPBOARD_DIR CHAIN...` - writes the clipboard JSON a copy of all nodes of each chain puts on the clipboard (`<chain>.copy.native.json`), and for each `<name>.clipboard.json` in `CLIPBOARD_DIR` the nodes and edges its paste into an empty chain creates (`<name>.paste.native.json`).
- `pane-search CATALOG QUERIES DRAGS OUT` - the node search menu's rows and pre-selected row for each query of `QUERIES` (one per line), and the rows offered for each dragged connection of `DRAGS` (a JSON array of `{name, schemaId, inputs, types, port, direction}`), with no favourites and no feature states.
- `execution-failures CATALOG EVENTS OUT` - the window's message of a failed run for each `execution-error` event (`{exception, source}`) of `EVENTS`.
- `eta-texts INPUT OUT` - an iterator node's ETA text for each language and number of seconds left of `INPUT` (`{seconds, text: {<language>: [...]}}`), written in the same shape.
- `edit-operations CATALOG OUT` - editing operations (delete, duplicate, connect into a connected input, disconnect, disable, lock, collapse, a dropdown or value change behind a connection, insert onto an edge) on one five-node chain: the graph and run request after each, and whether undo and redo restore it.
- `catalog-dump CATALOG OUTPUT [SOURCES [PAIRS]]` - each node of a node catalog alone in a chain, written as JSON: the node's facts, each input's editor facts and default, the visible inputs and optional-input buttons from the defaults, for every option of every dropdown and for the first 300 combinations of two dropdowns, the validity message and the output tags. With a sources file (a JSON array of `{name, schemaId, output, inputs, types}`), also each source's output offered to every input with a handle: accepted or refused with the reason, and once connected the visible inputs, validity and output tags. With a pairs file (`[{name, first, second}]`), also the first source into one input of every node and the second offered to another: accepted or refused, and the validity. For comparisons with the Electron interface.
- `chain-dump CATALOG CHAINS OUTPUT` - for each chain of `CHAINS` (a JSON array of `{nodes: [{schemaId, inputs, types}], edges: [{from, output, to, input}], final: {node, output}}`), the links native refuses, each node's validity, and whether the final output is accepted at every input with a handle of every node.
- `validity-timing CATALOG CHAIN REPEATS` opens a chain, times every node's card state and every connection, and measures private memory for the graph and its evaluated state.
- `type-samples CATALOG CASES OUTPUT` evaluates the final node of each stored graph and records its validity and literal output when available.
- `navi-vectors CASES OUTPUT` evaluates expression-language and set-operation vectors. The parity driver's `--category navi-core` generates expected values from the installed Navi reference and compares them with this dump.
- `navi-nodes CATALOG CASES OUTPUT` instantiates catalog functions with typed inputs, defaults, data adapters and runtime narrowing. The matching parity category also checks the application's intrinsics.

- `run INPUT_EXAMPLE BUNDLE_DIR NEW_WORK_DIR` - authors a 3-node Create Gradient + Save Image + View Image graph from the example's gradient literals, runs it against a staged bundle (`resources/src/run.py` and `python/python/python.exe`) with `<new-work-dir>/backend-storage`, and verifies live SSE completion, handle-v1 preview transport, the exported `experimental-gradient.png` and the preview bytes written to `live-preview.rgba`:

```powershell
& '.\native\build-app\chainner_app_tests.exe' run '<input-example.chn>' '<bundle-dir>' '<new-work-dir>'
```

Run `python -B native/tools/parity/run.py --all` from the repository root to compare the native evaluator with the Electron reference. Use `--quick` for a smaller graph and catalog sample, or `--category` to run one comparison. The driver uses the existing Node installation, offline Python environment and guarded job runner. Detailed disagreements are written to `native/build-app/parity/results.json`.

The editor computes numeric output labels in `src/core/navi/type_tags.cpp`. The former extractor helper, `tools/number-tags.ts`, remains available as a reference for the original formatting rules.
