// Command thenoise-provider serves one local TheNoise image model through the
// standard OA inference and content endpoint.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
	"github.com/openabstractions/abstraction-identity/listen"
	"os"
	"os/signal"
	"path/filepath"
	"time"

	thenoise "github.com/openabstractions/abstraction-provider-thenoise/go"
	resourceclient "github.com/openabstractions/abstraction-resource/go/client"
)

// The provider's documented defaults. A request or load whose caller carries
// a deadline runs to that deadline instead (FRAME-CALLER-DEADLINE).
const (
	// defaultMaxRun bounds one picture whose caller carries no deadline:
	// The engine answers a text2image request only once the picture is done,
	// and a request it never answers would hold the engine.
	defaultMaxRun = 10 * time.Minute
	// defaultReady bounds the engine's start for a load whose caller carries
	// no deadline: a cold start reads the DiT, VAE and text encoder from disk.
	defaultReady = 10 * time.Minute
	// forceStopWithin is how long a stop waits for the engine to exit after
	// asking before it ends the process tree.
	forceStopWithin = 20 * time.Second
	// idleUnload is how long the loaded model stays without use before its
	// memory lease goes back to the resource table.
	idleUnload = 2 * time.Minute
	// leaseRenew is how often a held lease is renewed, well inside the
	// table's lease term.
	leaseRenew = 10 * time.Second
	// leaseWait is how long a load waits for the resource table to grant its
	// lease before it answers busy and the caller decides again.
	leaseWait = time.Second
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string) error {
	if len(args) > 0 && args[0] == "engine" {
		return runEngine(ctx, args[1:], thenoise.InstallEngine)
	}
	flags := flag.NewFlagSet("thenoise-provider", flag.ContinueOnError)
	var endpoint, runtimeProgram, storeRoot, recordPath, auditPath, hostName string
	var engineDir, engineZIP, stateDir, dit, vae, textEncoder, model, device, resource, resourceEndpoint string
	var amount int64
	flags.StringVar(&endpoint, "endpoint", "", "OA native provider endpoint")
	flags.StringVar(&runtimeProgram, "runtime", "", "absolute path of the designated OA runtime executable")
	flags.StringVar(&storeRoot, "store", "", "private provider content directory")
	flags.StringVar(&recordPath, "records", "", "private provider content record file")
	flags.StringVar(&auditPath, "audit", "", "absolute provider audit journal (default: beside -records, <name>-audit.jsonl)")
	flags.StringVar(&hostName, "host", "thenoise-local", "declared provider host name")
	flags.StringVar(&engineDir, "engine-dir", "", `folder of the pinned TheNoise engine (default: %LOCALAPPDATA%\OA\engines\thenoise-0.9.1)`)
	flags.StringVar(&engineZIP, "engine-zip", "", "absolute path of the pinned TheNoise ZIP; installs the engine when no manifest is recorded")
	flags.StringVar(&stateDir, "state", "", "absolute private state folder for the engine manifest, sandbox and ROCm caches (default: beside -records, thenoise-state)")
	flags.StringVar(&dit, "dit", "", "absolute BF16 DiT model path")
	flags.StringVar(&vae, "vae", "", "absolute VAE model path")
	flags.StringVar(&textEncoder, "text-encoder", "", "absolute text encoder model path")
	flags.StringVar(&model, "model", "flux_klein", "exact model ID reported by TheNoise /health")
	flags.StringVar(&device, "device", "auto", "TheNoise device: auto (GPU when its readiness gate passes, else CPU), cpu or cuda")
	flags.StringVar(&resource, "resource", "memory", "OA resource lease name")
	flags.StringVar(&resourceEndpoint, "resource-endpoint", "", "OA resource service endpoint (default: the one the runtime names, else the installed one)")
	flags.Int64Var(&amount, "amount-bytes", 0, "required resource reservation amount in bytes")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("thenoise-provider: unexpected positional arguments")
	}
	if engineDir == "" {
		dir, err := thenoise.DefaultEngineDir()
		if err != nil {
			return err
		}
		engineDir = dir
	}
	if stateDir == "" {
		if !filepath.IsAbs(recordPath) {
			return errors.New("thenoise-provider: -records must be an absolute path")
		}
		stateDir = filepath.Join(filepath.Dir(recordPath), "thenoise-state")
	}
	if resourceEndpoint == "" {
		// The endpoint the starting runtime names (facade FAC-R8), else the
		// installed runtime's.
		resourceEndpoint = os.Getenv("ABSTRACTION_RESOURCE_ENDPOINT")
	}
	if resourceEndpoint == "" {
		resourceEndpoint, _ = bootstrap.InstalledEndpoint("resource-table-v1")
	}
	leases := resourceclient.NewWithTransport(listen.FrameClient{Endpoint: resourceEndpoint})
	report := func(err error) { fmt.Fprintln(os.Stderr, "thenoise-provider:", err) }
	managed, err := thenoise.NewRuntime(thenoise.ManagedConfig{
		Engine: thenoise.Config{Model: model, MaxRun: defaultMaxRun},
		Launch: thenoise.LaunchConfig{RuntimeDir: engineDir, StateDir: stateDir, EngineZIP: engineZIP, DiT: dit, VAE: vae,
			TextEncoder: textEncoder, Device: device, Sandboxed: true,
			ReadyTimeout: defaultReady, ForceTimeout: forceStopWithin},
		Leases: leases, Resource: resource, Amount: amount,
		Idle: idleUnload, Renew: leaseRenew, Wait: leaseWait,
		OnError: report,
	})
	if err != nil {
		return err
	}
	host, err := thenoise.NewManagedHost(thenoise.HostConfig{Endpoint: endpoint,
		RuntimePrograms: []string{runtimeProgram}, StoreRoot: storeRoot,
		RecordPath: recordPath, AuditPath: auditPath, HostName: hostName, OnError: report}, managed)
	if err != nil {
		managed.Close()
		return err
	}
	go managed.Run(ctx)
	serveErr := host.Serve(ctx)
	managed.Close()
	if ctx.Err() != nil {
		return nil
	}
	return serveErr
}

// runEngine installs the local engine without constructing a host or
// starting it. Setup supplies its journal-owned installation paths.
func runEngine(ctx context.Context, args []string, install func(context.Context, string, string, string) error) error {
	if len(args) > 0 && args[0] == "unlock" {
		return errors.New("TheNoise can't be removed in this version. Nothing was changed.")
	}
	if len(args) == 0 || args[0] != "install" {
		return errors.New("thenoise-provider: engine command is install")
	}
	flags := flag.NewFlagSet("thenoise-provider engine "+args[0], flag.ContinueOnError)
	engineDir := flags.String("engine-dir", "", "absolute pinned engine folder")
	stateDir := flags.String("state", "", "absolute private provider state folder")
	engineZIP := flags.String("engine-zip", "", "absolute pinned TheNoise ZIP (install only)")
	if err := flags.Parse(args[1:]); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("thenoise-provider: unexpected engine positional arguments")
	}
	if !filepath.IsAbs(*engineDir) || !filepath.IsAbs(*stateDir) {
		return errors.New("thenoise-provider: engine -engine-dir and -state must be absolute paths")
	}
	manifest := filepath.Join(*stateDir, thenoise.EngineFolderName+".manifest")
	if !filepath.IsAbs(*engineZIP) {
		return errors.New("thenoise-provider: engine install -engine-zip must be an absolute path")
	}
	return install(ctx, *engineZIP, *engineDir, manifest)
}
