//go:build windows

package thenoise

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/supervision"
	"github.com/openabstractions/abstraction-provider-kit/go/enginehttp"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-thenoise/go/shim"
)

// cpython312 is a CPython 3.12 python.exe itself, never py.exe: the shim's
// parent must be its launcher. OA_THENOISE_SPIKE_PYTHON names one, or the
// py launcher finds it.
func cpython312(t *testing.T) string {
	if python := os.Getenv("OA_THENOISE_SPIKE_PYTHON"); python != "" {
		return python
	}
	out, err := exec.Command("py", "-3.12", "-I", "-c", "import sys; print(sys.executable)").Output()
	if err != nil {
		t.Skipf("no CPython 3.12 found through py -3.12 (%v); set OA_THENOISE_SPIKE_PYTHON", err)
	}
	return strings.TrimSpace(string(out))
}

// copyTree copies the folder from into a new folder under parent.
func copyTree(t *testing.T, from, parent string) string {
	t.Helper()
	to := filepath.Join(parent, "standin")
	err := filepath.WalkDir(from, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(from, path)
		if err != nil {
			return err
		}
		if d.IsDir() {
			return os.MkdirAll(filepath.Join(to, rel), 0o700)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(to, rel), data, 0o600)
	})
	if err != nil {
		t.Fatal(err)
	}
	return to
}

// shimRun is one start of the shim on an inherited endpoint.
type shimRun struct {
	process *supervision.Process
	socket  string
	client  *http.Client
	output  string
}

// startShim creates an inherited endpoint as the provider kit does, starts
// python directly with the shim and the endpoint in folder dir, and closes
// this process's copy of the listener.
func startShim(t *testing.T, python, dir string, env, serve []string) *shimRun {
	t.Helper()
	parent := filepath.Join(shortTempDir(t), "s")
	socketDir, err := enginelaunch.NewSocketDir(parent)
	if err != nil {
		t.Fatal(err)
	}
	endpoint, err := enginelaunch.NewInheritedEndpoint(socketDir)
	if err != nil {
		t.Fatal(err)
	}
	args, err := shim.Arguments(endpoint.Argument(), engineModule, serve)
	if err != nil {
		t.Fatal(err)
	}
	output := filepath.Join(shortTempDir(t), "engine.log")
	log, err := os.Create(output)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { log.Close() })
	process, err := supervision.Start(context.Background(), supervision.Options{Executable: python, Args: args, Dir: dir,
		Env: append(env, endpoint.Environment()...), Stdout: log, Stderr: log, Inherit: endpoint.Inherit(), ForceTimeout: 30 * time.Second})
	if handed := endpoint.Handed(); handed != nil {
		t.Fatal(handed)
	}
	if err != nil {
		t.Fatalf("start %s: %v", python, err)
	}
	t.Cleanup(func() {
		//unchecked: Wait confirms the tree's end
		process.Stop()
		if _, err := process.Wait(); err != nil {
			t.Errorf("the engine's exit: %v", err)
		}
		if err := endpoint.Close(); err != nil {
			t.Error(err)
		}
		if err := socketDir.Remove(); err != nil {
			t.Error(err)
		}
	})
	client, err := enginehttp.NewInheritedClient(socketDir.Socket, process.Contains)
	if err != nil {
		t.Fatal(err)
	}
	return &shimRun{process: process, socket: socketDir.Socket, client: client, output: output}
}

func (r *shimRun) log() string {
	data, _ := os.ReadFile(r.output)
	return string(data)
}

// healthProbeInterval spaces retries while the engine imports its modules.
const healthProbeInterval = 250 * time.Millisecond

// health asks /health until it answers 200 or within passes.
func (r *shimRun) health(t *testing.T, within time.Duration) map[string]any {
	t.Helper()
	deadline := time.Now().Add(within)
	var last error
	for time.Now().Before(deadline) {
		if exit, done := r.process.Exit(); done {
			t.Fatalf("the engine exited (%+v) before it answered: %v\n%s", exit, last, r.log())
		}
		resp, err := r.client.Get("http://" + enginehttp.UnixHost + "/health")
		if err == nil {
			body, readErr := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			resp.Body.Close()
			if readErr == nil && resp.StatusCode == http.StatusOK {
				var health map[string]any
				if err := json.Unmarshal(body, &health); err != nil {
					t.Fatalf("/health answered %q: %v", body, err)
				}
				return health
			}
			err = fmt.Errorf("status %d, %q, %v", resp.StatusCode, body, readErr)
		}
		last = err
		time.Sleep(min(healthProbeInterval, time.Until(deadline)))
	}
	t.Fatalf("no answer from /health within %s: %v\n%s", within, last, r.log())
	return nil
}

// stranger dials the endpoint from another process of this account and
// reports how many bytes of answer it read.
func (r *shimRun) stranger(t *testing.T) string {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(self)
	cmd.Env = append(os.Environ(), strangerVariable+"="+r.socket)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("the stranger: %v", err)
	}
	return strings.TrimSpace(string(out))
}

// checkServes asks /health through the endpoint, has a stranger refused,
// asks again and checks the engine's tree holds no network socket.
func checkServes(t *testing.T, run *shimRun, within time.Duration) map[string]any {
	t.Helper()
	health := run.health(t, within)
	if health["status"] != "ok" {
		t.Fatalf("/health: %v", health)
	}
	if got := run.stranger(t); !strings.HasPrefix(got, "read=0 ") {
		t.Fatalf("a stranger was answered: %s\n%s", got, run.log())
	} else {
		report(t, "stranger: %s", got)
	}
	if again := run.health(t, 10*time.Second); again["status"] != "ok" {
		t.Fatalf("/health after the stranger: %v", again)
	}
	if err := enginelaunch.CheckSocketOnly(nil, run.process.Contains); err != nil {
		t.Fatalf("%v\n%s", err, run.log())
	}
	return health
}

// report logs a line and, when OA_THENOISE_SPIKE_OUT names a file, appends
// it there with the test's name.
func report(t *testing.T, format string, args ...any) {
	t.Helper()
	line := fmt.Sprintf(format, args...)
	t.Log(line)
	if file := os.Getenv("OA_THENOISE_SPIKE_OUT"); file != "" {
		f, err := os.OpenFile(file, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
		if err != nil {
			t.Error(err)
			return
		}
		defer f.Close()
		fmt.Fprintf(f, "%s: %s\n", t.Name(), line)
	}
}

// spikeEnvironment is a clean environment for a stand-in interpreter.
func spikeEnvironment(t *testing.T) []string {
	t.Helper()
	env, err := supervision.CleanEnvironment{Temp: shortTempDir(t), WindowsDefaultPath: true, Names: systemVariables,
		Set: []string{"PYTHONDONTWRITEBYTECODE=1"}}.Build()
	if err != nil {
		t.Fatal(err)
	}
	return env
}

// TestTheNoiseShimServesAnAdoptedSocket is E's spike: an inherited AF_UNIX
// endpoint created as the provider kit creates it, python started directly
// with the embedded shim, and HTTP through the endpoint with the kit's
// binding (BindInheritedUnixServer). The shim admits its launcher, refuses a
// stranger, and the tree holds no network socket.
//
// The stand-in run uses CPython 3.12 with a stand-in thenoise package and a
// stand-in uvicorn (testdata/standin). The TheNoise run uses the bundled
// python and uvicorn of the extracted pinned tree OA_THENOISE_ROOT names,
// serving TheNoise's real app without a model, on the CPU.
func TestTheNoiseShimServesAnAdoptedSocket(t *testing.T) {
	if len(shim.Source) > shim.MaxBytes {
		t.Fatalf("the shim is %d bytes, more than %d", len(shim.Source), shim.MaxBytes)
	}
	t.Run("cpython312-standin", func(t *testing.T) {
		python := cpython312(t)
		source, err := filepath.Abs(filepath.Join("testdata", "standin"))
		if err != nil {
			t.Fatal(err)
		}
		dir := copyTree(t, source, shortTempDir(t))
		run := startShim(t, python, dir, spikeEnvironment(t), []string{"--device", "cpu"})
		health := checkServes(t, run, time.Minute)
		if pid, _ := health["pid"].(float64); int(pid) != run.process.PID() {
			t.Fatalf("/health was served by process %v, the started interpreter is %d", health["pid"], run.process.PID())
		}
		if v, _ := health["python"].(string); !strings.HasPrefix(v, "3.12.") {
			t.Fatalf("served by Python %v", health["python"])
		}
		report(t, "served by CPython %v, process %d, from %s", health["python"], run.process.PID(), python)
	})
	t.Run("thenoise-model-free", func(t *testing.T) {
		root := os.Getenv("OA_THENOISE_ROOT")
		if root == "" {
			t.Skip("OA_THENOISE_ROOT names no extracted tree of the pinned ZIP")
		}
		if err := shim.CheckLauncher(filepath.Join(root, engineLauncher)); err != nil {
			t.Fatal(err)
		}
		for _, archive := range shim.KpackArchives {
			if _, err := os.Stat(filepath.Join(root, archive)); err != nil {
				t.Fatalf("the bundle's kpack archive: %v", err)
			}
		}
		env := shim.Environment(root, spikeEnvironment(t))
		run := startShim(t, filepath.Join(root, shim.Interpreter), root, env, []string{"--device", "cpu"})
		health := checkServes(t, run, 5*time.Minute)
		report(t, "TheNoise's python %d answered /health through the endpoint: %v", run.process.PID(), health)
	})
}
