# TheNoise provider contract

## Status

Development adapter for `abstraction.inference/image@1`. The provider wraps a
separately installed TheNoise HTTP engine; it does not bundle TheNoise or model
weights. Its CLI composes the shared image/content provider host and a lazy,
resource-leased engine process.

Binds: [inference.thrift](https://github.com/openabstractions/abstraction-inference/blob/main/inference.thrift)

The conventions every OA contract carries are stated once in [CONVENTIONS.md](https://github.com/openabstractions/abstractions/blob/main/idl/CONVENTIONS.md); a rule here that applies one cites its `CONV-` id.

## Engine boundary

**[TNS-E1] One generated image per call.** The adapter admits one generated image for its configured model and maps the
prompt, optional dimensions, and explicitly supported `thenoise/*` controls to
TheNoise's synchronous `POST /text2image` endpoint. It accepts only a bounded,
valid PNG response. Edit, multiple images, unknown controls, and required
controls TheNoise cannot honor are rejected before contacting the engine.

**[TNS-E2] One serialized call at a time.** TheNoise serves one selected model and has no per-request job identifier,
fine-grained progress, cancellation, or unload operation. OA reports coarse
waiting/loading/generating phases, not an engine completion estimate. Calls are serialized. Cancellation
of an active call stops the owned engine process tree and is complete only when
the supervisor confirms the tree has exited; cancellation while waiting for
the serialized slot does not affect the active call.
An unconfirmed stop reads `unavailable` with `engine:stop_unconfirmed` and keeps the slot until the owned tree's exit is confirmed.

**[TNS-E3] The engine serves on its inherited endpoint.** The engine's
binding is `http-inherited`, with the reason architect ruling 2026-11-28
point E gives (provider kit KIT-PK1, KIT-PK4). The provider creates the
AF_UNIX listener in the launch folder (`enginelaunch.NewInheritedEndpoint`),
checks the bundle launcher's SHA-256 against its pin and starts the
bundled `python.exe` directly with `-s`, OA's
embedded shim as the `-c` program, `oa-endpoint:<N>`, the bundle's Python
package and `serve` with the model paths and device. The listener and an
inheritable handle to the provider with `SYNCHRONIZE` and
`PROCESS_QUERY_LIMITED_INFORMATION`, named in the engine's environment as
`ABSTRACTION_LAUNCHER=oa-launcher:<H>`, are the only handles in the start's
handle list (`enginelaunch.NewInheritedEndpoint`), and the provider closes
its copies once the start returns.
The shim admits a connection only when `SIO_AF_UNIX_GETPEERPID` names its
parent at start, which the handle must name; a parent younger than the
shim is refused. Every request dials the endpoint and binds the server to
the engine's job with `BindInheritedUnixServer` before its first byte.
Once `/health` names the model, the generation's contained tree must hold
no TCP or bound UDP socket (`CheckSocketOnly`, inference CONTRACT.md
INF-EL2); otherwise readiness fails and the tree is stopped. For a
generation in its AppContainer, owner tables that cannot be read are a
diagnostic for the provider's report.

**[TNS-E4] The engine runs in its AppContainer.** Each launch runs where the
kernel denies the engine the network (provider kit KIT-P7, KIT-S3). The
sandbox grants read on the DiT, VAE and text encoder files. The engine
folder is read through its read-only engine ACL, which admits every
AppContainer. The launch folder admits this container alone and is the
engine's socket, `TEMP`, `TMP` and ROCm cache folder. A launch the sandbox
cannot hold runs without the deny, with the reason recorded in the
provider's log and kept by the generation.

**[TNS-E5] The engine's environment.** The engine starts with the kit's
clean environment (INF-EL1): the Windows system and profile variables
CPython and the HIP runtime resolve, computed from the kernel, the token
and the registry, a PATH of the Windows system folders, TEMP and TMP in
`engine-temp` under the provider's state, the reviewed switches and the
private ROCm cache folders. Nothing is inherited from the provider's
environment. The provider then applies the pinned launcher's bundle
folders before PATH and its five variables. A contained launch moves TEMP,
TMP and the caches into its launch folder and names the bundle's GPU code
archives in `ROCM_KPACK_PATH_PREFIX`.

## Qualified Windows behavior

The pinned portable gfx1151 bundle works through its official `thenoise.bat`
launcher on the Ryzen AI MAX+ 395 / Radeon 8060S target. A 512x512 CPU request
returned a valid PNG once. On 2026-11-28 the provider's own start in its
AppContainer, on the GPU, returned a 256x256 PNG from one step
(`TestLiveContainedNoiseRunsOnTheGPU`). See
`headless-strix-provider.md` (`../../research/adoption/headless-strix-provider.md`)
for exact versions, hashes, request settings, and evidence. No performance
claim is made from the single CPU request.

The GPU path runs under conditions 8 to 11 of the security review's GPU
addendum. The provider launches `--device cuda` only after its path gate
passes: every kernel file the bundled hipBLASLt and rocBLAS can open must
yield a path of at most 259 characters as they build it, or Windows long paths
must be on, or verified 8.3 names of the two `gfx1151` folders must bring it
within the limit. A GPU generation that ends in an access violation turns the
GPU off until the provider restarts. The ROCm code-object caches live in
provider-owned folders with a private ACL. The engine tree is proven against
the manifest of the pinned ZIP at every launch and held unchanged while the
engine runs (inference CONTRACT.md INF-F1..INF-F5). The recorded GPU run the
addendum requires before shipping is pending.

The E5 FP8 DiT asset was rejected by the pinned loader because of an
unsupported `input_scale` tensor. Do not remove or rewrite checkpoint metadata
to bypass this check. The tested BF16 DiT is a separate Apache-2.0 asset listed
in the qualification record.
