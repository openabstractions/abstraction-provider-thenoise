// Package shim starts the pinned bundle's bundled python.exe directly with
// OA's shim (decisions/RULING-2026-11-28-engines-off-tcp.md, E, and its
// amendment "the contained engine's launcher"). Started through cmd.exe and
// the bundle's launcher, the shim's parent would be cmd.exe and its
// launcher-pid admission would refuse every call (provider kit KIT-PK4).
// What the launcher does is held here as constants, and the launcher's
// SHA-256 is checked before every start, so a launcher that says otherwise
// refuses the start.
package shim

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// Source is OA's shim, serve.py: the provider passes it whole as the
// interpreter's -c program, and it is never written to disk.
//
//go:embed serve.py
var Source string

// MaxBytes bounds Source, so the whole program fits the start's command
// line with room for the model paths.
const MaxBytes = 8 << 10

// LauncherSHA256 pins the bundle's launcher, whose environment and
// interpreter flags the constants below repeat.
const LauncherSHA256 = "dc229673e78272e405324b7af9644061a6f60dbb4dd1330f5a11b5bc6e584c6b"

// ErrLauncherChanged refuses a start whose engine folder holds a launcher
// other than the pinned one.
var ErrLauncherChanged = errors.New("the engine folder's launcher differs from the pinned one; reinstall the engine from the pinned ZIP")

// Interpreter is the bundled interpreter the launcher runs.
const Interpreter = "python.exe"

// flags are the launcher's flags for it: no user site folder.
var flags = [...]string{"-s"}

// launcherPath are the folders the launcher puts before the PATH it
// receives, below the engine folder, in its order; "." is the folder itself.
var launcherPath = [...]string{
	`Lib\site-packages\_rocm_sdk_core\bin`,
	`Lib\site-packages\_rocm_sdk_core\lib`,
	`Lib\site-packages\_rocm_sdk_core\lib\llvm\lib`,
	`Lib\site-packages\_rocm_sdk_libraries\bin`,
	`Lib\site-packages\torch\lib`,
	`Lib\site-packages`,
	`.`,
}

// launcherVariables are the variables the launcher sets beside PATH.
var launcherVariables = [...]string{
	"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1",
	"MIOPEN_FIND_MODE=FAST",
	"TORCH_BLAS_PREFER_HIPBLASLT=1",
	"TORCH_COMPILE_DISABLE=1",
	"TORCHDYNAMO_DISABLE=1",
}

// KpackVariable names the archives ROCm's kpack loader searches before its
// own lookup.
const KpackVariable = "ROCM_KPACK_PATH_PREFIX"

// KpackArchives are the pinned bundle's GPU code archives below the engine
// folder. The kpack loader finds each relative to the library that needs
// it; inside an AppContainer that lookup fails ("archive not found:
// ../.kpack/torch_gfx1151.kpack") and the first GPU kernel fails with
// hipErrorInvalidKernelFile. A contained launch names them in
// KpackVariable (the ruling's amendment, E (a)).
var KpackArchives = [...]string{
	`Lib\site-packages\torch\.kpack\torch_gfx1151.kpack`,
	`Lib\site-packages\torchvision\.kpack\torchvision_gfx1151.kpack`,
	`Lib\site-packages\_rocm_sdk_libraries\.kpack\blas_lib_gfx1151.kpack`,
	`Lib\site-packages\_rocm_sdk_libraries\.kpack\fft_lib_gfx1151.kpack`,
	`Lib\site-packages\_rocm_sdk_libraries\.kpack\miopen_lib_gfx1151.kpack`,
	`Lib\site-packages\_rocm_sdk_libraries\.kpack\rand_lib_gfx1151.kpack`,
	`Lib\site-packages\_rocm_sdk_libraries\.kpack\solver_lib_gfx1151.kpack`,
	`Lib\site-packages\_rocm_sdk_libraries\.kpack\sparse_lib_gfx1151.kpack`,
}

// KpackPrefix is KpackVariable naming KpackArchives below root.
func KpackPrefix(root string) string {
	paths := make([]string, 0, len(KpackArchives))
	for _, archive := range KpackArchives {
		paths = append(paths, filepath.Join(root, archive))
	}
	return KpackVariable + "=" + strings.Join(paths, ";")
}

// CheckLauncher refuses a launcher file that is not the pinned one.
func CheckLauncher(file string) error {
	f, err := os.Open(file)
	if err != nil {
		return fmt.Errorf("the engine's launcher: %w", err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return fmt.Errorf("reading the engine's launcher: %w", err)
	}
	if hex.EncodeToString(h.Sum(nil)) != LauncherSHA256 {
		return ErrLauncherChanged
	}
	return nil
}

// Environment is env with the launcher's changes for the engine folder
// root: its folders before PATH and its variables, which replace any of the
// same name.
func Environment(root string, env []string) []string {
	folders := make([]string, 0, len(launcherPath)+1)
	for _, folder := range launcherPath {
		folders = append(folders, filepath.Join(root, folder))
	}
	set := map[string]string{}
	for _, kv := range launcherVariables {
		name, value, _ := strings.Cut(kv, "=")
		set[strings.ToUpper(name)] = value
	}
	out := make([]string, 0, len(env)+len(launcherVariables)+1)
	path := false
	for _, kv := range env {
		name, value, _ := strings.Cut(kv, "=")
		switch {
		case strings.EqualFold(name, "PATH"):
			path = true
			out = append(out, name+"="+strings.Join(append(folders, value), ";"))
		case set[strings.ToUpper(name)] != "":
		default:
			out = append(out, kv)
		}
	}
	if !path {
		out = append(out, "PATH="+strings.Join(folders, ";"))
	}
	return append(out, launcherVariables[:]...)
}

// Arguments are the interpreter's arguments: the flags, the shim as the -c
// program, the endpoint word, the engine's Python package and `serve` with
// its arguments. The launcher handle reaches the shim in its environment
// (enginelaunch.InheritedEndpoint.Environment).
func Arguments(endpoint, module string, serve []string) ([]string, error) {
	if len(Source) > MaxBytes {
		return nil, fmt.Errorf("the shim is %d bytes, more than %d", len(Source), MaxBytes)
	}
	args := append([]string(nil), flags[:]...)
	args = append(args, "-c", Source, endpoint, module, "serve")
	return append(args, serve...), nil
}
