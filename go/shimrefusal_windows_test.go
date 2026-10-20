//go:build windows

package thenoise

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-facade/go/supervision"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-thenoise/go/shim"
	"golang.org/x/sys/windows"
)

// The unproved launcher is rejected before serving. Preserve the fixture's
// existing one-minute budget for Python startup and reporting that refusal.
const shimStartupRefusalBudget = time.Minute

// refuseStart starts python with source as the shim on a fresh inherited
// endpoint, the environment env and the further handles inherit, and
// returns its exit code and output.
func refuseStart(t *testing.T, python, source string, env []string, launcher bool, inherit ...uintptr) (int, string) {
	t.Helper()
	dir, err := enginelaunch.NewSocketDir(filepath.Join(shortTempDir(t), "s"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dir.Remove() })
	endpoint, err := enginelaunch.NewInheritedEndpoint(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { endpoint.Close() })
	args, err := shim.Arguments(endpoint.Argument(), engineModule, []string{"--device", "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	args[2] = source
	if launcher {
		env = append(env, endpoint.Environment()...)
	}
	output := filepath.Join(shortTempDir(t), "engine.log")
	log, err := os.Create(output)
	if err != nil {
		t.Fatal(err)
	}
	defer log.Close()
	process, err := supervision.Start(context.Background(), supervision.Options{Executable: python, Args: args, Dir: shortTempDir(t),
		Env: env, Stdout: log, Stderr: log, Inherit: append(endpoint.Inherit(), inherit...), ForceTimeout: 10 * time.Second})
	if handed := endpoint.Handed(); handed != nil {
		t.Fatal(handed)
	}
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	var code int
	var waitErr error
	go func() { code, waitErr = process.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(shimStartupRefusalBudget):
		process.Stop()
		<-done
		t.Fatal("the shim did not refuse its start within a minute")
	}
	if waitErr != nil {
		t.Fatal(waitErr)
	}
	data, _ := os.ReadFile(output)
	return code, string(data)
}

// The shim refuses its start, with exit code 2 and before it touches its
// listener, when its launcher cannot be proved (the ruling's amendment "the
// contained engine's launcher", point 3): no ABSTRACTION_LAUNCHER, a
// handle that names a process other than its parent, and a parent younger
// than itself (a faked clock: the shim reads its own start time as zero).
func TestTheShimRefusesAnUnprovedLauncher(t *testing.T) {
	python := cpython312(t)
	env := spikeEnvironment(t)
	t.Run("no-variable", func(t *testing.T) {
		code, out := refuseStart(t, python, shim.Source, env, false)
		if code != 2 || !strings.Contains(out, "oa-launcher:<N>") {
			t.Fatalf("exit %d: %s", code, out)
		}
		report(t, "refused with exit %d: %s", code, strings.TrimSpace(out))
	})
	t.Run("another-process", func(t *testing.T) {
		other := exec.Command(python, "-I", "-c", "import time; time.sleep(60)")
		if err := other.Start(); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { other.Process.Kill(); other.Wait() })
		h, err := windows.OpenProcess(windows.SYNCHRONIZE|windows.PROCESS_QUERY_LIMITED_INFORMATION, true, uint32(other.Process.Pid))
		if err != nil {
			t.Fatal(err)
		}
		defer windows.CloseHandle(h)
		wrong := append(append([]string(nil), env...), fmt.Sprintf("%s=%s%d", enginelaunch.LauncherVariable, enginelaunch.LauncherPrefix, uintptr(h)))
		code, out := refuseStart(t, python, shim.Source, wrong, false, uintptr(h))
		if code != 2 || !strings.Contains(out, fmt.Sprintf("launcher handle names %d", other.Process.Pid)) {
			t.Fatalf("exit %d: %s", code, out)
		}
		report(t, "refused with exit %d: %s", code, strings.TrimSpace(out))
	})
	t.Run("younger-parent", func(t *testing.T) {
		const own = "k.GetProcessTimes(k.GetCurrentProcess(), b, x, x, x)"
		if !strings.Contains(shim.Source, own) {
			t.Fatal("the shim no longer reads its own start time as the test expects")
		}
		faked := strings.Replace(shim.Source, own, own+` and not setattr(b, "value", 0)`, 1)
		code, out := refuseStart(t, python, faked, env, true)
		if code != 2 || !strings.Contains(out, "the parent is younger than this process") {
			t.Fatalf("exit %d: %s", code, out)
		}
		report(t, "refused with exit %d: %s", code, strings.TrimSpace(out))
	})
}
