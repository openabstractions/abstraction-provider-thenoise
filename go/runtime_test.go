package thenoise

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"github.com/openabstractions/abstraction-identity/listen"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	identity "github.com/openabstractions/abstraction-identity"
	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-thenoise/go/shim"
	resourceclient "github.com/openabstractions/abstraction-resource/go/client"
)

func TestTransportDiagnosticIsInformationalAndPinsSelectedArchive(t *testing.T) {
	var log, output bytes.Buffer
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.NewJSONHandler(&log, nil)))
	t.Cleanup(func() { slog.SetDefault(previous) })
	logTransport(&output, "")
	for _, want := range []string{`"level":"INFO"`, `"engine":"TheNoise"`, EngineZIPSHA256, `"binding":"http-inherited"`,
		"TheNoise serves HTTP through uvicorn and has no OA IPC receiver", `"deny":"kernel"`} {
		if !strings.Contains(log.String(), want) {
			t.Fatalf("missing %q: %s", want, log.String())
		}
	}
	if !strings.Contains(output.String(), EngineZIPSHA256) {
		t.Fatal(output.String())
	}
}

// The engine is started as python.exe with the shim and `thenoise serve`'s
// model paths and device as separate arguments; no host or port is named,
// and auto becomes cpu.
func TestServeArgumentsNameTheModelsAndDeviceAlone(t *testing.T) {
	launch := LaunchConfig{DiT: `C:\Models\flux klein.safetensors`, VAE: `C:\Models\vae&x.safetensors`, TextEncoder: `C:\Models\qwen.safetensors`}
	want := []string{"--dit", `C:\Models\flux klein.safetensors`, "--vae", `C:\Models\vae&x.safetensors`,
		"--text-encoder", `C:\Models\qwen.safetensors`, "--device", "cpu"}
	if got := serveArguments(launch, "auto"); !slices.Equal(got, want) {
		t.Fatalf("serve arguments %q, want %q", got, want)
	}
	args, err := shim.Arguments("oa-endpoint:12", engineModule, serveArguments(launch, "cuda"))
	if err != nil {
		t.Fatal(err)
	}
	if len(args) < 7 || args[0] != "-s" || args[1] != "-c" || args[2] != shim.Source || args[3] != "oa-endpoint:12" ||
		args[4] != engineModule || args[5] != "serve" || args[len(args)-1] != "cuda" {
		t.Fatalf("interpreter arguments %q", args)
	}
	for _, arg := range args[3:] {
		if strings.Contains(arg, "--host") || strings.Contains(arg, "--port") {
			t.Fatalf("an argument names a network address: %q", args)
		}
	}
}

func TestReadyRequiresActualHealthStatusAndModels(t *testing.T) {
	// Exact health response captured from the pinned 0.9.1 engine after loading.
	response := `{"status":"ok","models":["flux_klein"],"capabilities":{"edit":true,"kv_cache":true},"pixel_channels":3}`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("unexpected health path %s", r.URL.Path)
		}
		_, _ = fmt.Fprint(w, response)
	}))
	defer server.Close()
	_, process := healthEngine(t, server)
	if err := process.Ready(context.Background()); err != nil {
		t.Fatal(err)
	}
	response = `{"status":"ok","models":["different","flux_klein"]}`
	if err := process.Ready(context.Background()); err != nil {
		t.Fatal("configured model in list failed readiness:", err)
	}
	for _, invalid := range []string{
		`{"status":"ok","models":["different"]}`,
		`{"status":"ok","models":[]}`,
		`{"status":"ok","model":"flux_klein"}`,
		`{"status":"loading","models":["flux_klein"]}`,
		`{"status":"ok","models":"flux_klein"}`,
	} {
		response = invalid
		if err := process.Ready(context.Background()); err == nil {
			t.Fatalf("invalid health passed readiness: %s", response)
		}
	}
}

// healthEngine is a ready-checked generation whose health server stands
// at server, whose contained tree is this test process and whose owner
// table holds sockets alone; sampled marks it as running without the deny.
func healthEngine(t *testing.T, server *httptest.Server, sockets ...identity.Socket) (*Runtime, *engineProcess) {
	t.Helper()
	owner := &Runtime{cfg: ManagedConfig{Engine: Config{Endpoint: server.URL, Model: "flux_klein"},
		Launch: LaunchConfig{ReadyTimeout: 100 * time.Millisecond}}}
	owner.sockets = func() ([]identity.Socket, error) { return sockets, nil }
	process := &engineProcess{client: server.Client(), owner: owner, sampled: "a test generation",
		contains: func(pid int, _ time.Time) (bool, error) { return pid == os.Getpid(), nil }}
	process.alive.Store(true)
	return owner, process
}

// Inference CONTRACT.md INF-EL2: once /health answers, the generation's
// contained tree holds no TCP or bound UDP socket. A tree that holds one
// fails readiness, and the holder stops it; so does an owner table that
// cannot be read for a generation that runs without the kernel's deny. For
// a generation in its AppContainer that table is a diagnostic.
func TestReadyRefusesANetworkSocketInTheTree(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprint(w, `{"status":"ok","models":["flux_klein"]}`)
	}))
	defer server.Close()
	addr := netip.MustParseAddrPort(strings.TrimPrefix(server.URL, "http://"))
	// Tree membership reads process creation times, which identity reads on
	// Windows only, the one platform where this provider starts an engine.
	if runtime.GOOS == "windows" {
		_, process := healthEngine(t, server, identity.Socket{Proto: "tcp", Addr: addr.Addr(), Port: int(addr.Port()), PID: os.Getpid()})
		if err := process.Ready(context.Background()); !errors.Is(err, enginelaunch.ErrNetworkSocket) {
			t.Fatalf("a tree holding a TCP socket passed readiness: %v", err)
		}
	}
	_, process := healthEngine(t, server, identity.Socket{Proto: "tcp", Addr: addr.Addr(), Port: int(addr.Port()), PID: os.Getpid() + 1})
	if err := process.Ready(context.Background()); err != nil {
		t.Fatalf("a socket outside the tree failed readiness: %v", err)
	}
	_, process = healthEngine(t, server)
	process.owner.sockets = func() ([]identity.Socket, error) { return nil, errors.New("no owner table") }
	if err := process.Ready(context.Background()); !errors.Is(err, enginelaunch.ErrSocketsUnread) {
		t.Fatalf("an unreadable owner table passed a sampled readiness: %v", err)
	}
	var reported []error
	process.owner.cfg.OnError = func(err error) { reported = append(reported, err) }
	process.sampled = ""
	if err := process.Ready(context.Background()); err != nil || len(reported) != 1 {
		t.Fatalf("an unreadable owner table for a contained generation: %v, reported %v", err, reported)
	}
}

func TestManagedHostDeclaresExactModelWithoutStartingEngine(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("official launcher is Windows only")
	}
	dir := t.TempDir()
	launch := LaunchConfig{RuntimeDir: dir, StateDir: filepath.Join(dir, "state"), DiT: filepath.Join(dir, "dit.safetensors"), VAE: filepath.Join(dir, "vae.safetensors"),
		TextEncoder: filepath.Join(dir, "text.safetensors"), Device: "cpu",
		ReadyTimeout: time.Minute, ForceTimeout: time.Second}
	managed, err := NewRuntime(ManagedConfig{Engine: Config{Model: "flux_klein", MaxRun: time.Minute},
		Launch: launch, Leases: resourceclient.NewWithTransport(listen.FrameClient{}), Resource: "memory", Amount: 1, Wait: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer managed.Close()
	if reason, ok := managed.Admit(context.Background(), nil, "flux_klein"); !ok || reason != "" {
		t.Fatalf("valid model refused: %q", reason)
	}
	if managed.current != nil {
		t.Fatal("admission launched engine")
	}
	// The undeclared word is pytorch's and Lemonade's; not_permitted would
	// fail a durable job as a rights refusal (INF-A5).
	if reason, ok := managed.Admit(context.Background(), nil, "other"); ok || reason != "model:undeclared" {
		t.Fatalf("wrong model admitted: %q", reason)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	endpoint := fmt.Sprintf(`\\.\pipe\thenoise-host-test-%d-%d`, os.Getpid(), time.Now().UnixNano())
	leafDone, err := listen.UseTestRuntimeLeaf(endpoint)
	if err != nil {
		t.Fatal(err)
	}
	defer leafDone()
	host, err := NewManagedHost(HostConfig{Endpoint: endpoint, RuntimePrograms: []string{exe}, StoreRoot: filepath.Join(dir, "store"),
		RecordPath: filepath.Join(dir, "records.json"), HostName: "thenoise-fixture"}, managed)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	if managed.active == nil || managed.current != nil {
		t.Fatal("host activity was not wired or engine started early")
	}
	// A closing runtime is unavailable: a recovered job waits for the next
	// process instead of failing as refused.
	managed.Close()
	if reason, ok := managed.Admit(context.Background(), nil, "flux_klein"); ok || reason != "unavailable" {
		t.Fatalf("a closed runtime admitted: %q %v", reason, ok)
	}
}

// The managed host routes its one declared model to TheNoise's engine: a
// request for it is refused by the engine (one image per request), never
// no_host. A provider whose router missed its host would answer no_host
// "router:not-here", as pytorchd's image service did until 2026-11-09.
// routeEndpoints numbers the routing test's pipes within this test process.
var routeEndpoints atomic.Int64

func TestManagedHostRoutesItsModelToTheEngine(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("official launcher is Windows only")
	}
	dir := t.TempDir()
	launch := LaunchConfig{RuntimeDir: dir, StateDir: filepath.Join(dir, "state"), DiT: filepath.Join(dir, "dit.safetensors"), VAE: filepath.Join(dir, "vae.safetensors"),
		TextEncoder: filepath.Join(dir, "text.safetensors"), Device: "cpu",
		ReadyTimeout: time.Minute, ForceTimeout: time.Second}
	managed, err := NewRuntime(ManagedConfig{Engine: Config{Model: "flux_klein", MaxRun: time.Minute},
		Launch: launch, Leases: resourceclient.NewWithTransport(listen.FrameClient{}), Resource: "memory", Amount: 1, Wait: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer managed.Close()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	endpoint := fmt.Sprintf(`\\.\pipe\thenoise-route-test-%d-%d`, os.Getpid(), routeEndpoints.Add(1))
	leafDone, err := listen.UseTestRuntimeLeaf(endpoint)
	if err != nil {
		t.Fatal(err)
	}
	defer leafDone()
	host, err := NewManagedHost(HostConfig{Endpoint: endpoint, RuntimePrograms: []string{exe}, StoreRoot: filepath.Join(dir, "store"),
		RecordPath: filepath.Join(dir, "records.json"), HostName: "thenoise-fixture"}, managed)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	ctx := inference.WithDesignatedRuntime(inference.WithRoute(context.Background(), inference.RouteNative, exe))
	caller := inference.Subject{Account: "test", Program: exe}
	request := wire.ImageRequest{Model: "flux_klein", Mode: wire.ImageModeGenerate, Prompt: "a lighthouse", Size: "auto", Count: 2,
		Guarantees: []wire.RequestGuarantee{wire.RequestGuaranteeLocalOnly}}
	if a := host.Provider.StartImage(ctx, caller, request); a.Outcome != wire.StartOutcomeUnsupportedFeature || a.Reason != "count" {
		t.Fatalf("declared model: %+v, wanted the engine's own count refusal", a)
	}
	if managed.current != nil {
		t.Fatal("a refused request started the engine")
	}
}
