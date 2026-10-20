# abstraction-provider-thenoise

*For operators and provider authors.*

TheNoise is a standalone image engine, a program that makes pictures from
text prompts on this machine; this provider connects it to OA's native image
contract, `abstraction.inference/image@1`. The engine binary, its portable environment, and model files are
operator supplied; this repository does not bundle or download them.

**What's new here:** A standalone image engine starts when an authorized
request arrives, from a folder proved against its pinned archive, under an OA
resource reservation.

The adapter supports one configured model, one generated image per request,
and bounded PNG output. It maps supported prompt controls to TheNoise's local
HTTP API. Calls are serialized because TheNoise serves one model and one
generation at a time. Active-call cancellation stops the owned engine process
tree and completes only after the supervisor confirms the tree has exited.

## Platform qualification

Windows x64 only: the one pinned artifact is the `win-x64` build. The
provider starts its bundled `python.exe` with its launcher's environment
and flags. Tests of the engine start and of 8.3 short names skip off
Windows.

The pinned release runs on an AMD `gfx1151` GPU. Its bundled hipBLASLt and
rocBLAS crash on the first GPU request when the path of a kernel file they open
reaches 260 characters with Windows long paths off; the readiness gate below
handles that.

## Engine installation and checks

The provider runs one artifact: `thenoise-0.9.1-rocm10.1.0-gfx1151-win-x64.zip`
with SHA-256 `0a639633d6aff9523190c557f2377ba8ef4afab5b02644b3778082793cbdf737`.
The engine folder defaults to `%LOCALAPPDATA%\OA\engines\thenoise-0.9.1`. Under
`C:\Users` that path is 49 characters plus the profile folder name, which fits
the limit for names of up to 38 characters. The provider extracts only into
folders of 87 characters or fewer; a longer folder is refused with a request
to choose a shorter one with `-engine-dir`.

- `-engine-zip` names a local copy of the ZIP. When no manifest has been
  recorded, the provider checks the ZIP's SHA-256 before reading any entry and
  extracts it into an empty or absent engine folder. It records the path,
  SHA-256 and size of every file in a manifest under `-state`. The manifest's
  own SHA-256 is pinned in the source. An existing folder is kept only when it
  equals the ZIP.
- Installing gives every folder of the engine the shared provider kit's
  read-only ACL (inference CONTRACT.md INF-F3). Each launch proves the engine
  folder against that manifest through `providerhost/enginefiles`: a full hash
  at the first launch of the provider process and after any refusal, and
  otherwise a check of each file's ID, size and times against the record
  `thenoise-0.9.1.files` beside the manifest. The files stay open with read
  sharing only until the engine exits. A changed, missing or extra file or
  folder, a link, or a folder without the read-only ACL refuses the launch.
- `-device auto`, the default, runs on the GPU when the readiness gate passes
  and on the CPU otherwise. `-device cuda` refuses instead of falling back.
  `-device cpu` never uses the GPU.
- The readiness gate runs before every GPU launch. For each file under
  `Lib\site-packages\_rocm_sdk_libraries\bin\hipblaslt\library\gfx1151` and
  `…\bin\rocblas\library\gfx1151` it counts the engine folder's length, 1,
  the file's path below the engine folder, and the separators the library
  inserts: 1 for hipBLASLt, 2 for rocBLAS. Above 259 with `LongPathsEnabled`
  not 1, the provider sets `HIPBLASLT_TENSILE_LIBPATH` and
  `ROCBLAS_TENSILE_LIBPATH` to the 8.3 names of the two `gfx1151` folders. It
  does so only when each 8.3 name is shorter, passes the same count, and
  resolves through `GetFinalPathNameByHandleW` to that folder under the
  bundle's resolved path with no reparse point on the way. Otherwise it
  refuses: "The TheNoise engine folder is too deep for its GPU libraries; move
  it closer to the drive root." `/health` turns ready before any kernel file
  opens and is no evidence of GPU readiness.
- A GPU generation that exits with 0xC0000005 turns GPU launches off until the
  provider restarts.
- ROCm's comgr and MIOpen caches hold GPU code the engine loads unchecked. The
  provider points `AMD_COMGR_CACHE_DIR`, `MIOPEN_USER_DB_PATH` and
  `MIOPEN_CUSTOM_CACHE_DIR` at folders under `-state\rocm-cache`. Each folder
  has a protected ACL granting only the provider account, SYSTEM and
  Administrators. The provider empties the caches when the bundle, the account
  or an ACL changes, or when an entry has another owner or is a link. An
  engine in its AppContainer keeps these caches in its launch folder instead,
  which goes with the launch.
- The engine receives the Windows system variables, a `PATH` of the Windows
  system folders, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_HUB_DISABLE_TELEMETRY=1`, `PYTHONDONTWRITEBYTECODE=1` (the engine
  folders are read-only), the three cache folders and, on the GPU, the
  gate's two variables. Credentials and every other provider variable stay
  behind. On top of these the provider applies what the bundle's pinned
  launcher sets: its bundle folders before `PATH`,
  `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `MIOPEN_FIND_MODE=FAST`,
  `TORCH_BLAS_PREFER_HIPBLASLT=1`, `TORCH_COMPILE_DISABLE=1` and
  `TORCHDYNAMO_DISABLE=1`. It never sets `ROCBLAS_USE_HIPBLASLT` or
  `PYTORCH_TUNABLEOP_ENABLED`. A contained engine also receives
  `ROCM_KPACK_PATH_PREFIX`, naming the bundle's eight GPU code archives:
  inside an AppContainer ROCm's kpack loader cannot find them beside the
  libraries that need them, and the first GPU kernel fails with
  `hipErrorInvalidKernelFile`.

The E5 FP8 DiT checkpoint is refused by the pinned TheNoise loader because it
contains an unsupported `input_scale` tensor. Do not remove or rewrite the
checkpoint metadata. The tested BF16 DiT is licensed Apache-2.0 by Comfy-Org;
TheNoise and model licenses remain separate from this provider. See
[`CONTRACT.md`](CONTRACT.md) and `NOTICE`.

The provider starts the bundled `python.exe` directly, with the bundle
launcher's environment and its `-s` flag held as constants, after checking
the launcher's SHA-256; a launcher other than the pinned one refuses the
start. Its working directory is the read-only engine folder. OA's shim,
`go/shim/serve.py`, is embedded in the provider and passed whole as the
`-c` program; it is never written to disk. The shim serves the app the
engine's `serve` command builds through uvicorn on the AF_UNIX listener
the provider creates and hands over as `oa-endpoint:<N>` (binding
`http-inherited`,
architect ruling 2026-11-28, E). It admits a connection only when the
kernel names its parent, the provider, as the peer. It holds the
inherited handle to the provider that `ABSTRACTION_LAUNCHER=oa-launcher:<H>`
names, so that id is not reused while it serves. The provider's HTTP client
(`enginehttp.NewInheritedClient`) binds every connection to the engine's
job with `BindInheritedUnixServer`. The engine tree holds
no TCP or UDP socket: the shim replaces CPython's loopback-TCP
`socketpair`, which asyncio uses, with an AF_UNIX pair in the launch
folder that admits only the shim's own process id and removes its listener
once connected.

Each launch runs in its AppContainer, where the kernel denies the engine
the network (provider kit KIT-P7). Its sandbox grants read on the three
model files. The engine folder is read through its read-only engine ACL,
and the launch folder is the engine's socket, temporary and ROCm cache
folder. A launch the sandbox cannot hold runs without the deny, with the
reason in the provider's log, and its sockets are checked at readiness.
The executable keeps the engine stopped until an authorized image
operation is accepted; model loading then appears as coarse OA operation
progress. The provider publishes
output into its private store; the OA runtime copies verified bytes into the
application-authorized store before delivering a result.

Build `./cmd/thenoise-provider` from the Go module, then register the executable
as an on-demand native provider with an `image@1` declaration for its exact
configured model. The executable requires a designated OA runtime path,
provider endpoint, private store/record paths, the BF16 DiT, VAE and text
encoder paths, and a positive OA resource reservation. The engine folder and
state folder have defaults. For example, its arguments are:

```text
-endpoint <native-provider-endpoint> -runtime <absolute-oa-runtime-exe>
-store <absolute-private-store-dir> -records <absolute-record-file>
-engine-zip <absolute-pinned-thenoise-zip> -dit <absolute-bf16-dit>
-vae <absolute-vae> -text-encoder <absolute-qwen-text-encoder>
-model flux_klein -resource memory
-amount-bytes <operator-memory-reservation>
```

`-state` defaults to `thenoise-state` beside `-records`.

The default resource endpoint is the local OA resource service; use
`-resource-endpoint` when explicitly configured. The native endpoint and
resource endpoint are OA IPC addresses. The engine's endpoint lives in a
launch folder under the per-user socket root `%LOCALAPPDATA%\oa\s`.
TheNoise starts only after an authorized request.

## Development

Requires Go 1.26 or later. Run the focused adapter tests from the abstractions
workspace:

```text
go test ./openabstractions-flat/abstraction-provider-thenoise/go/...
```

The adapter does not implement edit mode, multi-image output, fine-grained
generation progress, or per-request engine unload. Unsupported features are
rejected before the engine is contacted.

## Status

Development provider for `abstraction.inference/image@1`.
