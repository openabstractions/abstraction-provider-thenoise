package thenoise

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-facade/go/supervision"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-provider-kit/go/enginehttp"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/gpufamily"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
	"github.com/openabstractions/abstraction-provider-thenoise/go/shim"
	"github.com/openabstractions/abstraction-resource/go/holder"
	router "github.com/openabstractions/abstraction-router/go"
)

// EngineZIPSHA256 pins the one reviewed TheNoise artifact,
// thenoise-0.9.1-rocm10.1.0-gfx1151-win-x64.zip of lemonade-sdk/thenoise
// release thenoise-0.9.1-rocm10.1.0 (research/security-reviews/
// thenoise-0.9.1-rocm10.1.0-gfx1151-win-x64.md, condition 1). The provider
// verifies it before reading any entry of the ZIP.
const EngineZIPSHA256 = "0a639633d6aff9523190c557f2377ba8ef4afab5b02644b3778082793cbdf737"

// EngineZIPBytes is that artifact's size, recorded by the same review.
const EngineZIPBytes int64 = 1633390238

// EngineManifestSHA256 pins the manifest recorded from that ZIP: the path,
// SHA-256 and size of each of its files. The extracted tree is verified
// against the manifest before every launch.
const EngineManifestSHA256 = "fd011267b18703b8092fe283a299824d57d9d63b5c208f56397a0886111339aa"

// EngineFolderName is the folder the provider extracts the pinned engine into
// below %LOCALAPPDATA%\OA\engines. engineID is the id the provider's engine
// fact and its endpoint description name the engine by (architect ruling
// 2026-11-28 B, amendment).
const EngineFolderName, engineID = "thenoise-0.9.1", "thenoise"

// engineLauncher is the bundle's launcher below the engine folder, and
// engineModule the bundle's Python package, which bears the engine's id.
const engineLauncher, engineModule = engineID + ".bat", engineID

// engineReason is why the engine is reached on http-inherited, as the
// ruling words it (decisions/RULING-2026-11-28-engines-off-tcp.md, E).
const engineReason = "TheNoise serves HTTP through uvicorn and has no OA IPC receiver"

// DefaultEngineDir is %LOCALAPPDATA%\OA\engines\thenoise-0.9.1. Under C:\Users
// it is 49 characters plus the profile folder name, within MaxEngineDirLength
// for profile folder names of up to 38 characters.
func DefaultEngineDir() (string, error) {
	local := os.Getenv("LOCALAPPDATA")
	if local == "" || !filepath.IsAbs(local) {
		return "", errors.New("thenoise: LOCALAPPDATA is required for the default engine folder")
	}
	return filepath.Join(local, "OA", "engines", EngineFolderName), nil
}

// manifestFile is where the engine manifest lives in the provider state.
func manifestFile(stateDir string) string {
	return filepath.Join(stateDir, EngineFolderName+".manifest")
}

// LaunchConfig names the portable TheNoise installation, the provider's
// private state folder and the three model files. The provider starts the
// bundled python.exe with thenoise.bat's environment and flags, which it
// holds as constants (shimlaunch.go). EngineZIP, when set, is the pinned ZIP
// the provider installs from when no manifest has been recorded yet.
type LaunchConfig struct {
	RuntimeDir  string
	StateDir    string
	EngineZIP   string
	DiT         string
	VAE         string
	TextEncoder string
	Device      string
	// Sockets is the folder the launch folders of the engine's endpoint
	// are made in; empty is the provider kit's per-user socket root
	// (enginelaunch.SocketRoot).
	Sockets string
	// Sandboxed runs each launch in its AppContainer, where the kernel
	// denies the engine the network (provider kit KIT-P7). A launch the
	// sandbox cannot hold runs without the deny, with the reason recorded.
	Sandboxed      bool
	ReadyTimeout   time.Duration
	ForceTimeout   time.Duration
	Stdout, Stderr *os.File
}

// ManagedConfig combines one local image model, its explicit resource lease,
// and the supported TheNoise launcher paths.
type ManagedConfig struct {
	Engine   Config
	Launch   LaunchConfig
	Leases   holder.Leases
	Resource string
	Amount   int64
	Idle     time.Duration
	Renew    time.Duration
	Wait     time.Duration
	OnError  func(error)
}

// Runtime owns the engine's process generations and their resource leases.
type Runtime struct {
	cfg     ManagedConfig
	holder  *holder.Holder
	engine  *Engine
	mu      sync.RWMutex
	current *engineProcess
	active  func(string) bool
	closed  atomic.Bool
	// probe, cacheSec and manifestPin are the gate's system questions, the
	// cache guard's account and ACL operations and the manifest pin; tests
	// replace them.
	probe    gpuProbe
	cacheSec cacheSecurity
	// families reads this computer's graphics families; nil reads
	// gpufamily.Machine. Tests replace it.
	families    func() ([]string, error)
	manifestPin string
	// files proves and holds the engine tree for this provider process
	// (INF-F1..INF-F4); tests give it a fake folder ACL.
	files *programfiles.Verifier
	// gpuOff latches after a GPU generation exits with an access violation
	// (security review condition 8); it clears only with a new provider.
	gpuOff atomic.Bool
	// sockets reads the socket owner tables for the engine's socket check;
	// nil reads them through abstraction-identity. Tests replace it.
	sockets func() ([]identity.Socket, error)
}

type ownedEngineTree interface {
	PID() int
	Stop() error
	Wait() (int, error)
}

type engineProcess struct {
	proc ownedEngineTree
	// contains answers whether a process belongs to this generation's
	// contained tree: the supervised job's membership.
	contains identity.TreeContains
	client   *http.Client
	owner    *Runtime
	gpu      bool
	alive    atomic.Bool
	// hold keeps the engine tree's files open with read sharing only until
	// the process tree's exit is confirmed.
	hold *programfiles.Hold
	// sampled is why this generation runs without the kernel's network
	// deny, or "" when its AppContainer denies it (provider kit KIT-P7).
	sampled string
	// cleaned publishes the sole wait result and, on confirmed exit, the
	// completion of cleanup. An unknown exit does not release the holds.
	cleaned      chan struct{}
	waitErr      error
	forceTimeout time.Duration
	stopOnce     sync.Once
	stopBy       time.Time
}

// statusAccessViolation is the exit code of a process killed by an
// unhandled access violation, python.exe's own.
const statusAccessViolation = 0xC0000005

// ErrGPUCrashed refuses a --device cuda launch after a GPU generation of this
// provider crashed with an access violation.
var ErrGPUCrashed = errors.New("TheNoise crashed on the GPU; GPU launches stay off until the provider restarts.")

// gpuCrashed latches a GPU access violation before another generation can
// start. The diagnosis may be reported once cleanup has been published.
func (p *engineProcess) gpuCrashed(code int) bool {
	return p.gpu && uint32(code) == statusAccessViolation && p.owner.gpuOff.CompareAndSwap(false, true)
}

// NewRuntime prepares the image callback and lazy resource owner. It starts no
// process; an accepted operation acquires the lease and runs the launcher.
func NewRuntime(cfg ManagedConfig) (*Runtime, error) {
	if cfg.Engine.Model == "" || cfg.Engine.MaxRun <= 0 || cfg.Leases == nil || cfg.Resource == "" || cfg.Amount <= 0 {
		return nil, errors.New("thenoise: model, max run, resource lease and positive amount are required")
	}
	if err := validateLaunch(cfg.Launch); err != nil {
		return nil, err
	}
	// The engine serves only on its inherited endpoint (http-inherited).
	cfg.Engine.Endpoint = "http://" + enginehttp.UnixHost
	r := &Runtime{cfg: cfg, probe: systemGPUProbe(), cacheSec: systemCacheSecurity(), manifestPin: EngineManifestSHA256,
		files: programfiles.NewVerifier(programfiles.Options{})}
	h, err := holder.New(holder.Options{Leases: cfg.Leases, Resource: cfg.Resource, Idle: cfg.Idle, Renew: cfg.Renew, Wait: cfg.Wait, OnError: cfg.OnError,
		Active: func(name string) bool {
			r.mu.RLock()
			active := r.active
			r.mu.RUnlock()
			return active != nil && active(name)
		}})
	if err != nil {
		return nil, err
	}
	r.holder = h
	r.engine = managedEngine(cfg.Engine, r.acquire)
	r.engine.onError = cfg.OnError
	return r, nil
}

// Engine returns the provider callback supplied to providerhost.NewImage.
func (r *Runtime) Engine() *Engine { return r.engine }

// Admit checks the configured single model without loading it. Slow resource
// acquisition and readiness happen inside the accepted operation, where they
// remain cancellable and visible through operation progress. Another model
// reads model:undeclared (45bfa74923). Rights owns not_permitted, which
// fails a durable job when returned by its hook (inference INF-A5).
// A closing runtime reads unavailable. A job recovered by the next process asks again.
func (r *Runtime) Admit(ctx context.Context, _ *router.Host, model string) (string, bool) {
	if ctx.Err() != nil {
		return "caller", false
	}
	if model != r.cfg.Engine.Model {
		return "model:undeclared", false
	}
	if r.closed.Load() {
		return "unavailable", false
	}
	return "", true
}

// BindActivity connects the lease holder's yield guard to the inference
// provider's pending, executing and retained operation activity.
func (r *Runtime) BindActivity(active func(string) bool) error {
	if active == nil {
		return errors.New("thenoise: activity callback required")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.active != nil {
		return errors.New("thenoise: activity callback already bound")
	}
	r.active = active
	return nil
}

func (r *Runtime) ensure(ctx context.Context) error {
	return r.holder.Ensure(ctx, r.cfg.Engine.Model, func() (holder.Component, error) {
		return holder.Component{Amount: r.cfg.Amount, Start: func(context.Context) (holder.Owned, error) {
			owned, err := r.start(ctx)
			if owned == nil {
				return nil, err
			}
			return owned, err
		}}, nil
	})
}

func (r *Runtime) acquire(ctx context.Context) (func(), *http.Client, func() error, error) {
	if r.closed.Load() {
		return nil, nil, nil, errors.New("provider closing")
	}
	end, err := r.holder.Begin(ctx, r.cfg.Engine.Model)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := r.ensure(ctx); err != nil {
		end()
		return nil, nil, nil, err
	}
	r.mu.RLock()
	current := r.current
	r.mu.RUnlock()
	if current == nil || !current.Alive() {
		end()
		return nil, nil, nil, errors.New("TheNoise generation unavailable")
	}
	return end, current.client, current.stopAndWait, nil
}

// start proves and holds the engine tree, checks the pinned thenoise.bat,
// creates the launch folder and its inherited endpoint, and starts the
// bundled python.exe directly with OA's shim, in the launch's AppContainer
// when the sandbox holds it (decisions/RULING-2026-11-28-engines-off-tcp.md,
// E). Only the engine's job holds the endpoint once the start returns.
func (r *Runtime) start(ctx context.Context) (*engineProcess, error) {
	device, env, hold, err := r.preflight(ctx)
	if err != nil {
		if r.cfg.OnError != nil {
			r.cfg.OnError(err)
		}
		return nil, err
	}
	launch := r.cfg.Launch
	if err := shim.CheckLauncher(filepath.Join(launch.RuntimeDir, engineLauncher)); err != nil {
		hold.Release()
		return nil, err
	}
	// Each model path must be a regular file, so none becomes a folder
	// grant of the sandbox.
	for _, path := range []string{launch.DiT, launch.VAE, launch.TextEncoder} {
		info, err := os.Stat(path)
		if err == nil && !info.Mode().IsRegular() {
			err = fmt.Errorf("%s is not a regular file", path)
		}
		if err != nil {
			hold.Release()
			return nil, fmt.Errorf("a model file of the engine: %w", err)
		}
	}
	contained, sampled := r.contain()
	closeSandbox := func() {
		if contained != nil {
			contained.Close()
		}
	}
	container := ""
	if contained != nil {
		container = contained.SID
	}
	dir, err := r.launchFolder(container)
	if err != nil {
		closeSandbox()
		hold.Release()
		return nil, err
	}
	if container != "" {
		if env, err = containedEnvironment(env, dir.Dir, launch.RuntimeDir); err != nil {
			closeSandbox()
			return nil, errors.Join(err, dir.Remove(), hold.Release())
		}
	}
	endpoint, err := enginelaunch.NewInheritedEndpoint(dir)
	if err != nil {
		closeSandbox()
		return nil, errors.Join(err, dir.Remove(), hold.Release())
	}
	cleanup := func() error {
		err := errors.Join(endpoint.Close(), dir.Remove())
		closeSandbox()
		return err
	}
	args, err := shim.Arguments(endpoint.Argument(), engineModule, serveArguments(launch, device))
	if err != nil {
		return nil, errors.Join(err, cleanup(), hold.Release())
	}
	stdout, stderr := launch.Stdout, launch.Stderr
	if stdout == nil {
		stdout = os.Stdout
	}
	if stderr == nil {
		stderr = os.Stderr
	}
	logTransport(stderr, sampled)
	// The handle list holds the endpoint and the handle to this process the
	// shim names its launcher by, in ABSTRACTION_LAUNCHER (the ruling's
	// amendment "the contained engine's launcher").
	process, err := supervision.Start(ctx, supervision.Options{Executable: filepath.Join(launch.RuntimeDir, shim.Interpreter), Args: args,
		Dir: launch.RuntimeDir, Env: append(shim.Environment(launch.RuntimeDir, env), endpoint.Environment()...),
		Stdin: os.Stdin, Stdout: stdout, Stderr: stderr, Inherit: endpoint.Inherit(), ForceTimeout: launch.ForceTimeout, Container: container})
	// Only the engine's job holds the listener and the launcher handle from
	// here (ruling 47's addendum, point 1).
	handedErr := endpoint.Handed()
	if err != nil {
		return nil, errors.Join(err, handedErr, cleanup(), hold.Release())
	}
	client, clientErr := enginehttp.NewInheritedClient(dir.Socket, process.Contains)
	handedErr = errors.Join(handedErr, clientErr)
	current := &engineProcess{proc: process, contains: process.Contains, owner: r, gpu: device == "cuda", hold: hold,
		sampled: sampled, client: client, cleaned: make(chan struct{}), forceTimeout: launch.ForceTimeout}
	return r.adoptStarted(current, handedErr, cleanup)
}

// adoptStarted gives the one waiter custody of the started tree even when
// endpoint handoff failed. The holder keeps the rejected occurrence's lease
// and stops it without ever making it callable.
func (r *Runtime) adoptStarted(current *engineProcess, handedErr error, cleanup func() error) (*engineProcess, error) {
	if handedErr == nil {
		current.alive.Store(true)
		r.mu.Lock()
		r.current = current
		r.mu.Unlock()
	}
	go current.watch(cleanup)
	if handedErr != nil {
		return current, fmt.Errorf("closing the provider's copy of the engine endpoint: %w", handedErr)
	}
	return current, nil
}

// containedEnvironment is env for an engine in its AppContainer: TEMP, TMP
// and the ROCm cache variables name the launch folder dir, which admits
// the container alone and goes with the launch, and shim.KpackVariable
// names the bundle's GPU code archives below the engine folder root.
func containedEnvironment(env []string, dir, root string) ([]string, error) {
	set := map[string]string{"TEMP": dir, "TMP": dir}
	for _, c := range cacheFolders {
		folder := filepath.Join(dir, c.folder)
		if err := os.Mkdir(folder, 0o700); err != nil {
			return nil, err
		}
		set[c.variable] = folder
	}
	out := make([]string, 0, len(env)+1)
	for _, kv := range env {
		name, _, _ := strings.Cut(kv, "=")
		if value, ok := set[strings.ToUpper(name)]; ok {
			kv = name + "=" + value
		}
		if !strings.EqualFold(name, shim.KpackVariable) {
			out = append(out, kv)
		}
	}
	return append(out, shim.KpackPrefix(root)), nil
}

// serveArguments are `serve`'s arguments for launch on device, the one the
// preflight chose; auto is never passed on. They name no host or port: the
// engine serves only on its inherited endpoint.
func serveArguments(launch LaunchConfig, device string) []string {
	if device != "cuda" {
		device = "cpu"
	}
	return []string{"--dit", launch.DiT, "--vae", launch.VAE, "--text-encoder", launch.TextEncoder, "--device", device}
}

// SandboxFolder holds the engine's sandbox manifests in the provider's
// state folder, one per launch set: the state folder, the pinned tree and
// the three model files.
func SandboxFolder(state string) string { return filepath.Join(state, "engine-sandbox") }

// contain prepares the AppContainer one launch runs in (shim.Contain), or
// returns nil and the reason this launch runs without the kernel's deny.
func (r *Runtime) contain() (*sandbox.Launch, string) {
	launch := r.cfg.Launch
	if !launch.Sandboxed {
		return nil, "this provider was started without the engine sandbox"
	}
	l, err := shim.Contain(engineID, launch.RuntimeDir, launch.StateDir, r.manifestPin, SandboxFolder(launch.StateDir),
		[]string{launch.DiT, launch.VAE, launch.TextEncoder})
	if err != nil {
		return nil, "the engine sandbox could not hold this launch: " + err.Error()
	}
	return l, ""
}

// launchFolder makes this launch's folder under the socket root, admitting
// container when the engine runs in one.
func (r *Runtime) launchFolder(container string) (*enginelaunch.SocketDir, error) {
	parent := r.cfg.Launch.Sockets
	if parent == "" {
		var err error
		if parent, err = enginelaunch.SocketRoot(); err != nil {
			return nil, err
		}
	}
	if container != "" {
		return enginelaunch.NewSocketDirAdmitting(parent, container)
	}
	return enginelaunch.NewSocketDir(parent)
}

// logTransport records the engine's binding and its network deny.
func logTransport(output io.Writer, sampled string) {
	binding := noiseBinding.Binding
	slog.Info("engine transport", "engine", "TheNoise", "pin", EngineZIPSHA256, "binding", binding, "reason", engineReason)
	// A sampled engine runs without the kernel's network deny (provider
	// kit KIT-P7); its sockets are checked at readiness.
	network := []any{"deny", "kernel"}
	if sampled != "" {
		network = []any{"deny", "sampled", "reason", sampled}
	}
	slog.Info("engine network", append([]any{"engine", "TheNoise"}, network...)...)
	if output != nil {
		//unchecked: informational diagnostics do not alter the admitted launch
		fmt.Fprintf(output, "INFO engine=TheNoise pin=%s binding=%s reason=%q\n", EngineZIPSHA256, binding, engineReason)
	}
}

// preflight runs before every launch. It installs the engine from the pinned
// ZIP when no manifest exists and a ZIP is configured, proves the tree
// against the pinned manifest and holds it (INF-F1..INF-F4), chooses the
// device, keeps the ROCm cache folders private and returns the device, the
// complete engine environment and the hold the launch keeps until the engine
// exits.
//
// Device choice: cpu stays cpu. cuda runs on the GPU only when this
// computer's graphics hold the bundle's TargetFamily, the readiness gate
// passes and no GPU generation has crashed; otherwise the launch is refused.
// auto runs on the GPU under the same three conditions and on the CPU
// otherwise, reporting why.
func (r *Runtime) preflight(ctx context.Context) (string, []string, *programfiles.Hold, error) {
	launch := r.cfg.Launch
	manifest := manifestFile(launch.StateDir)
	if launch.EngineZIP != "" {
		if _, err := os.Stat(manifest); errors.Is(err, fs.ErrNotExist) {
			if err := installEngine(ctx, r.files, launch.EngineZIP, EngineZIPSHA256, EngineZIPBytes, launch.RuntimeDir, manifest, r.manifestPin); err != nil {
				return "", nil, nil, err
			}
		}
	}
	hold, err := launchEngine(ctx, r.files, launch.RuntimeDir, manifest, r.manifestPin)
	if err != nil {
		return "", nil, nil, err
	}
	device, env, err := r.chooseDevice()
	if err != nil {
		hold.Release()
		return "", nil, nil, err
	}
	return device, env, hold, nil
}

// machineFamilies is this computer's graphics families.
func (r *Runtime) machineFamilies() ([]string, error) {
	if r.families != nil {
		return r.families()
	}
	return gpufamily.Machine()
}

// chooseDevice applies the GPU gate and the cache guard to a proven tree.
func (r *Runtime) chooseDevice() (string, []string, error) {
	launch := r.cfg.Launch
	device := "cpu"
	var gpu []string
	if launch.Device == "cuda" || launch.Device == "auto" {
		var err error
		if r.gpuOff.Load() {
			err = ErrGPUCrashed
		} else if machine, readErr := r.machineFamilies(); readErr != nil {
			err = fmt.Errorf("this computer's graphics could not be read: %w", readErr)
		} else if err = gpuFamilyGate(machine); err == nil {
			gpu, err = gpuGate(launch.RuntimeDir, r.probe)
		}
		switch {
		case err == nil:
			device = "cuda"
		case launch.Device == "cuda" && errors.As(err, new(*gpufamily.MismatchError)):
			return "", nil, err
		case launch.Device == "cuda":
			return "", nil, fmt.Errorf("thenoise: engine folder %s: %w", launch.RuntimeDir, err)
		default:
			gpu = nil
			if r.cfg.OnError != nil {
				r.cfg.OnError(fmt.Errorf("thenoise: running on the CPU; engine folder %s: %w", launch.RuntimeDir, err))
			}
		}
	}
	reason, err := prepareCaches(launch.StateDir, r.manifestPin, r.cacheSec)
	if err != nil {
		return "", nil, err
	}
	if reason != "" && reason != cachesNew && r.cfg.OnError != nil {
		r.cfg.OnError(fmt.Errorf("thenoise: ROCm caches emptied: %s", reason))
	}
	env, err := launchEnv(launch.StateDir, gpu, r.cfg.OnError)
	if err != nil {
		return "", nil, fmt.Errorf("thenoise: engine environment: %w", err)
	}
	return device, env, nil
}

func (p *engineProcess) PID() int    { return p.proc.PID() }
func (p *engineProcess) Alive() bool { return p.alive.Load() }

func (p *engineProcess) report(err error) {
	var onError func(error)
	if p.owner != nil {
		onError = p.owner.cfg.OnError
	}
	reportEngineError(onError, err)
}

// watch alone joins native exit and releases the generation's holds. Report
// only after publishing the result so a diagnostic cannot delay lease cleanup.
func (p *engineProcess) watch(cleanup func() error) {
	code, waitErr := p.proc.Wait()
	crashed := p.gpuCrashed(code)
	p.alive.Store(false)
	p.waitErr = waitErr
	var cleanupErr error
	if waitErr == nil {
		cleanupErr = p.hold.Release()
		if cleanup != nil {
			cleanupErr = errors.Join(cleanupErr, cleanup())
		}
		if p.owner != nil {
			p.owner.mu.Lock()
			if p.owner.current == p {
				p.owner.current = nil
			}
			p.owner.mu.Unlock()
		}
	}
	close(p.cleaned)
	if crashed {
		p.report(ErrGPUCrashed)
	}
	if waitErr != nil {
		p.report(fmt.Errorf("thenoise: waiting for the engine tree: %w", waitErr))
	}
	if cleanupErr != nil {
		p.report(fmt.Errorf("thenoise: cleaning up the engine generation: %w", cleanupErr))
	}
}

var errEngineStopDeadline = errors.New("thenoise: engine stop or cleanup did not complete before its deadline")

type stopUnconfirmedError struct {
	cause   error
	process *engineProcess
}

func (e *stopUnconfirmedError) Error() string { return e.cause.Error() }
func (e *stopUnconfirmedError) Unwrap() error { return e.cause }

func (p *engineProcess) stopResult(err error) error {
	if err != nil {
		return &stopUnconfirmedError{cause: err, process: p}
	}
	return nil
}

// stopAndWait requests one native stop and gives all callers the same budget
// to observe joined cleanup. The waiter can still confirm exit later, on
// which a subsequent holder check can return the lease.
func (p *engineProcess) stopAndWait() error {
	select {
	case <-p.cleaned:
		return p.stopResult(p.waitErr)
	default:
	}
	p.stopOnce.Do(func() {
		p.alive.Store(false)
		p.stopBy = time.Now().Add(p.forceTimeout)
		go func() {
			select {
			case <-p.cleaned:
				return
			default:
			}
			if err := p.proc.Stop(); err != nil {
				p.report(fmt.Errorf("thenoise: stopping the engine tree: %w", err))
			}
		}()
	})
	if remaining := time.Until(p.stopBy); remaining > 0 {
		timer := time.NewTimer(remaining)
		defer timer.Stop()
		select {
		case <-p.cleaned:
			return p.stopResult(p.waitErr)
		case <-timer.C:
		}
	}
	select {
	case <-p.cleaned:
		return p.stopResult(p.waitErr)
	default:
		return p.stopResult(errEngineStopDeadline)
	}
}
func (p *engineProcess) Stop() bool { return p.stopAndWait() == nil }

// Ready waits until the engine answers its health check, by ctx's deadline,
// the loading caller's, or after ReadyTimeout when ctx carries none.
func (p *engineProcess) Ready(ctx context.Context) error {
	deadline := time.Now().Add(p.owner.cfg.Launch.ReadyTimeout)
	if caller, ok := ctx.Deadline(); ok {
		deadline = caller
	}
	// A connect that can never succeed ends readiness after
	// enginehttp.UnreachableFor, the rule every engine readiness keeps.
	var run enginehttp.UnreachableRun
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		if !p.Alive() {
			return errors.New("thenoise: owned engine exited before readiness")
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, p.owner.cfg.Engine.Endpoint+"/health", nil)
		if err == nil {
			resp, doErr := p.client.Do(req)
			if end := run.Note(doErr); end != nil {
				return fmt.Errorf("thenoise: readiness: %w", end)
			}
			if doErr == nil {
				data, readErr := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
				_ = resp.Body.Close()
				if readErr == nil && resp.StatusCode == http.StatusOK {
					var health struct {
						Status string   `json:"status"`
						Models []string `json:"models"`
					}
					if json.Unmarshal(data, &health) == nil && health.Status == "ok" && slices.Contains(health.Models, p.owner.cfg.Engine.Model) {
						return p.socketsOnly()
					}
				}
			}
		}
		if !time.Now().Before(deadline) {
			return errors.New("thenoise: readiness timeout or configured model absent from /health")
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(250 * time.Millisecond):
		}
	}
}

// socketsOnly is the provider kit's socket check (inference CONTRACT.md
// INF-EL2, provider kit KIT-P5) of the generation's contained tree once it
// reports ready: the tree holds no TCP or bound UDP socket. For a generation
// the kernel denies the network, owner tables it could not read are a
// diagnostic for the provider's report. A socket it finds is a failed
// readiness, and the holder stops the tree and releases its lease.
func (p *engineProcess) socketsOnly() error {
	err := enginelaunch.CheckSocketOnly(p.owner.sockets, p.contains)
	if err != nil && p.sampled == "" && p.contains != nil && errors.Is(err, enginelaunch.ErrSocketsUnread) {
		if p.owner.cfg.OnError != nil {
			p.owner.cfg.OnError(err)
		}
		return nil
	}
	return err
}

func (r *Runtime) Run(ctx context.Context) { r.holder.Run(ctx) }

// Close releases all held resource leases only after their process trees stop.
func (r *Runtime) Close() {
	if r.closed.CompareAndSwap(false, true) {
		r.holder.Close()
	}
}

func validateLaunch(cfg LaunchConfig) error {
	for label, path := range map[string]string{"runtime directory": cfg.RuntimeDir, "state directory": cfg.StateDir, "DiT": cfg.DiT, "VAE": cfg.VAE, "text encoder": cfg.TextEncoder} {
		if !filepath.IsAbs(path) {
			return fmt.Errorf("thenoise: %s must be an absolute path", label)
		}
	}
	if cfg.EngineZIP != "" && !filepath.IsAbs(cfg.EngineZIP) {
		return errors.New("thenoise: engine ZIP must be an absolute path")
	}
	switch cfg.Device {
	case "", "cpu", "cuda", "auto":
	default:
		return errors.New("thenoise: device must be auto, cpu or cuda (PyTorch ROCm device word)")
	}
	if cfg.ReadyTimeout <= 0 || cfg.ForceTimeout <= 0 {
		return errors.New("thenoise: readiness and process-exit timeouts are required")
	}
	return nil
}
