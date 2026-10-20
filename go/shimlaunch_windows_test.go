//go:build windows

package thenoise

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-provider-thenoise/go/shim"
)

// The interpreter receives thenoise.bat's PATH folders before the clean
// PATH and its five variables, which replace any of the same name.
func TestShimEnvironmentRepeatsTheLauncher(t *testing.T) {
	root := `C:\E\thenoise-0.9.1`
	got := shim.Environment(root, []string{`Path=C:\Windows\system32`, "TORCHDYNAMO_DISABLE=0", "TEMP=C:\\T"})
	want := []string{
		`Path=C:\E\thenoise-0.9.1\Lib\site-packages\_rocm_sdk_core\bin;C:\E\thenoise-0.9.1\Lib\site-packages\_rocm_sdk_core\lib;` +
			`C:\E\thenoise-0.9.1\Lib\site-packages\_rocm_sdk_core\lib\llvm\lib;C:\E\thenoise-0.9.1\Lib\site-packages\_rocm_sdk_libraries\bin;` +
			`C:\E\thenoise-0.9.1\Lib\site-packages\torch\lib;C:\E\thenoise-0.9.1\Lib\site-packages;C:\E\thenoise-0.9.1;C:\Windows\system32`,
		"TEMP=C:\\T",
		"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1", "MIOPEN_FIND_MODE=FAST", "TORCH_BLAS_PREFER_HIPBLASLT=1",
		"TORCH_COMPILE_DISABLE=1", "TORCHDYNAMO_DISABLE=1",
	}
	if !slices.Equal(got, want) {
		t.Fatalf("environment\n%q\nwant\n%q", got, want)
	}
}

// A contained engine's TEMP, TMP and ROCm caches are its launch folder,
// and the kpack loader is given the bundle's archives.
func TestContainedEnvironmentUsesTheLaunchFolder(t *testing.T) {
	dir := t.TempDir()
	got, err := containedEnvironment([]string{"TEMP=C:\\T", "Tmp=C:\\T", "AMD_COMGR_CACHE_DIR=C:\\S\\comgr", "ROCM_KPACK_PATH_PREFIX=C:\\X", "OS=Windows_NT"}, dir, `C:\E`)
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(got, "\n")
	for _, want := range []string{"TEMP=" + dir, "Tmp=" + dir, "AMD_COMGR_CACHE_DIR=" + filepath.Join(dir, "comgr"), "OS=Windows_NT",
		`ROCM_KPACK_PATH_PREFIX=C:\E\Lib\site-packages\torch\.kpack\torch_gfx1151.kpack;`} {
		if !strings.Contains(joined, want) {
			t.Fatalf("missing %q in %q", want, got)
		}
	}
	if strings.Contains(joined, `C:\X`) || strings.Count(joined, "ROCM_KPACK_PATH_PREFIX=") != 1 {
		t.Fatalf("the kpack variable was not replaced: %q", got)
	}
	for _, c := range cacheFolders {
		if info, err := os.Stat(filepath.Join(dir, c.folder)); err != nil || !info.IsDir() {
			t.Fatalf("cache folder %s: %v", c.folder, err)
		}
	}
}

// A thenoise.bat other than the pinned one refuses the start.
func TestALauncherOtherThanThePinnedOneRefusesTheStart(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "thenoise.bat"), []byte("@echo off\r\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := shim.CheckLauncher(filepath.Join(dir, "thenoise.bat")); !errors.Is(err, shim.ErrLauncherChanged) {
		t.Fatalf("a changed thenoise.bat: %v", err)
	}
	if err := shim.CheckLauncher(filepath.Join(t.TempDir(), "thenoise.bat")); err == nil {
		t.Fatal("a missing thenoise.bat passed")
	}
}
