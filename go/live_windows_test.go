//go:build windows

package thenoise

import (
	"bytes"
	"context"
	"image/png"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/supervision"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
	resourceclient "github.com/openabstractions/abstraction-resource/go/client"

	"github.com/openabstractions/abstraction-identity/listen"
)

// liveRuntime is the provider's Runtime over the extracted pinned tree
// OA_THENOISE_ROOT names, with the three model files OA_THENOISE_DIT,
// OA_THENOISE_VAE and OA_THENOISE_TEXT_ENCODER name. The tree is installed
// as the provider installs it: proved against the pinned ZIP
// OA_THENOISE_ZIP and given the read-only engine ACL. OA_THENOISE_STATE
// names a state folder to keep between runs; the default is a new one. The
// engine's output goes to the returned log file.
func liveRuntime(t *testing.T, device string, sandboxed bool) (*Runtime, string, *[]error) {
	t.Helper()
	need := func(name string) string {
		value := os.Getenv(name)
		if value == "" {
			t.Skipf("%s is not set; set OA_THENOISE_ROOT, OA_THENOISE_ZIP, OA_THENOISE_DIT, OA_THENOISE_VAE and OA_THENOISE_TEXT_ENCODER", name)
		}
		return value
	}
	root, zip := need("OA_THENOISE_ROOT"), need("OA_THENOISE_ZIP")
	dit, vae, encoder := need("OA_THENOISE_DIT"), need("OA_THENOISE_VAE"), need("OA_THENOISE_TEXT_ENCODER")
	state := os.Getenv("OA_THENOISE_STATE")
	if state == "" {
		state = filepath.Join(shortTempDir(t), "state")
	}
	output := filepath.Join(shortTempDir(t), "engine.log")
	log, err := os.Create(output)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { log.Close() })
	var mu sync.Mutex
	reported := &[]error{}
	r, err := NewRuntime(ManagedConfig{Engine: Config{Model: "flux_klein", MaxRun: 10 * time.Minute},
		Launch: LaunchConfig{RuntimeDir: root, StateDir: state, EngineZIP: zip, DiT: dit, VAE: vae, TextEncoder: encoder,
			Device: device, Sockets: filepath.Join(shortTempDir(t), "s"), Sandboxed: sandboxed,
			ReadyTimeout: 15 * time.Minute, ForceTimeout: 30 * time.Second, Stdout: log, Stderr: log},
		Leases: resourceclient.NewWithTransport(listen.FrameClient{}), Resource: "memory", Amount: 1,
		OnError: func(err error) {
			mu.Lock()
			*reported = append(*reported, err)
			mu.Unlock()
			t.Logf("provider: %v", err)
		}})
	if err != nil {
		t.Fatal(err)
	}
	return r, output, reported
}

// liveStart is the provider's own start and readiness of one generation,
// stopped and waited for when the test ends.
func liveStart(t *testing.T, r *Runtime, output string) *engineProcess {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	began := time.Now()
	current, err := r.start(ctx)
	if err != nil {
		t.Fatalf("start: %v", err)
	}
	t.Cleanup(func() {
		if err := current.stopAndWait(); err != nil {
			t.Errorf("the engine's exit: %v", err)
		}
	})
	if err := current.Ready(ctx); err != nil {
		data, _ := os.ReadFile(output)
		t.Fatalf("readiness: %v\n%s", err, data)
	}
	report(t, "start to ready: %s (device %s, sampled %q)", time.Since(began).Round(time.Millisecond), r.cfg.Launch.Device, current.sampled)
	return current
}

// TestTheNoiseServesOnTheInheritedEndpoint is E's production launch: the
// provider's Runtime proves the pinned tree, checks thenoise.bat's pin and
// starts the bundled python.exe directly with the embedded shim on an
// inherited endpoint. It is ready once /health names the model through the
// endpoint and the engine's tree holds no TCP or UDP socket
// (CheckSocketOnly). A stranger of the same account is refused. It runs on
// the CPU and outside the sandbox, so the endpoint alone is under test.
func TestTheNoiseServesOnTheInheritedEndpoint(t *testing.T) {
	r, output, _ := liveRuntime(t, "cpu", false)
	current := liveStart(t, r, output)
	if current.sampled == "" {
		t.Fatal("an unsandboxed launch recorded no reason for running without the deny")
	}
	resp, err := current.client.Get(r.cfg.Engine.Endpoint + "/health")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/health %d", resp.StatusCode)
	}
	if err := enginelaunch.CheckSocketOnly(nil, current.contains); err != nil {
		t.Fatal(err)
	}
	process, ok := current.proc.(*supervision.Process)
	if !ok || process == nil {
		t.Fatalf("the live launch needs a supervised process, got %T", current.proc)
	}
	run := &shimRun{process: process, socket: socketOf(t, current), output: output}
	if got := run.stranger(t); !strings.HasPrefix(got, "read=0 ") {
		t.Fatalf("a stranger was answered: %s", got)
	} else {
		report(t, "stranger: %s", got)
	}
	data, _ := os.ReadFile(output)
	report(t, "engine %d ready through the endpoint; engine output:\n%s", current.PID(), data)
}

// socketOf is the generation's endpoint path, read from its launch folder
// under the runtime's socket root.
func socketOf(t *testing.T, current *engineProcess) string {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(current.owner.cfg.Launch.Sockets, "*", enginelaunch.SocketName))
	if err != nil || len(matches) != 1 {
		t.Fatalf("the launch's socket: %v %v", matches, err)
	}
	return matches[0]
}

// TestLiveContainedNoiseRunsOnTheGPU is TheNoise's GPU path inside its
// AppContainer (decisions/RULING-2026-11-28-engines-off-tcp.md, E;
// provider kit KIT-P7): the provider's Runtime, sandboxed, starts the
// engine on the GPU with read on its model files alone, and one short
// generation (256x256, one step) returns a PNG through the endpoint. The
// sandbox is removed afterwards and every access list it changed is
// restored. Set OA_LIVE_CONTAINED_GPU=1 beside liveRuntime's variables.
func TestLiveContainedNoiseRunsOnTheGPU(t *testing.T) {
	if os.Getenv("OA_LIVE_CONTAINED_GPU") != "1" {
		t.Skip("set OA_LIVE_CONTAINED_GPU=1 with OA_THENOISE_ROOT, OA_THENOISE_ZIP and the three model files")
	}
	r, output, _ := liveRuntime(t, "cuda", true)
	t.Cleanup(func() { removeLiveSandboxes(t, r.cfg.Launch.StateDir) })
	current := liveStart(t, r, output)
	if current.sampled != "" {
		t.Fatalf("the engine runs without the kernel's deny: %s", current.sampled)
	}
	e := managedEngine(r.cfg.Engine, func(context.Context) (func(), *http.Client, func() error, error) {
		return func() {}, current.client, current.stopAndWait, nil
	})
	request := wire.ImageRequest{Model: "flux_klein", Mode: wire.ImageModeGenerate, Prompt: "a red lighthouse on a cliff",
		Size: "256x256", Count: 1, Extensions: map[string]string{"thenoise/steps": "1", "thenoise/seed": "42"}}
	began := time.Now()
	reply := e.Run(t.Context(), "flux_klein", request, nil, nil)
	took := time.Since(began)
	data, _ := os.ReadFile(output)
	if reply.Outcome != wire.ReplyOutcomeCompleted || len(reply.Images) != 1 {
		t.Fatalf("generation: %v %q\n%s", reply.Outcome, reply.Reason, data)
	}
	picture, err := png.Decode(bytes.NewReader(reply.Images[0].Data))
	if err != nil || picture.Bounds().Dx() != 256 || picture.Bounds().Dy() != 256 {
		t.Fatalf("the picture: %v %v", err, picture)
	}
	if !strings.Contains(string(data), "model 'flux_klein' on cuda through OA's endpoint") {
		t.Fatalf("the engine did not serve on the GPU:\n%s", data)
	}
	report(t, "contained engine %d made a 256x256 PNG of %d bytes in %s on the GPU; engine output:\n%s",
		current.PID(), len(reply.Images[0].Data), took.Round(time.Millisecond), data)
}

// removeLiveSandboxes takes back every sandbox the test's state holds, as
// Setup's removal does (KIT-S4), and fails on any access list it could not
// restore.
func removeLiveSandboxes(t *testing.T, state string) {
	t.Helper()
	manifests, err := filepath.Glob(filepath.Join(SandboxFolder(state), "*.json"))
	if err != nil {
		t.Error(err)
		return
	}
	for _, manifest := range manifests {
		removal, err := sandbox.Remove(manifest, false)
		if err != nil {
			t.Errorf("remove %s: %v", manifest, err)
			continue
		}
		if len(removal.Changed) > 0 || !removal.ProfileDeleted {
			t.Errorf("removal %s: %+v", manifest, removal)
		}
	}
}
