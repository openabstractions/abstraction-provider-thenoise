//go:build windows

package shim

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
)

// sandboxMu keeps this provider's own builds of one sandbox from
// interleaving; the kit's lock keeps every other process out (KIT-S2).
var sandboxMu sync.Mutex

// Contain prepares the AppContainer one launch runs in, where the kernel
// denies the engine the network (provider kit KIT-P7, KIT-S3). The sandbox
// grants read on the model files and nothing else. The engine folder root
// is read through its read-only engine ACL, which admits every
// AppContainer. The launch folder is the engine's socket, temporary and
// ROCm cache folder; it admits the container alone and goes with the
// launch. The engine writes no output file: its picture returns over the
// endpoint. A launch set's sandbox, named by state, pin and the model
// files' identities, is made at its first launch and remade when a build
// stopped before it finished; manifests live in folder, and the profile is
// oa.engine.<provider>.<provider>.<label>. The returned launch is held
// until the engine has ended.
func Contain(provider, root, state, pin, folder string, models []string) (*sandbox.Launch, error) {
	read, err := programfiles.ContainersRead(root)
	if err != nil {
		return nil, fmt.Errorf("the engine folder's access list: %w", err)
	}
	if !read {
		return nil, errors.New("the engine folder's access list does not let AppContainers read it; install the engine again")
	}
	key := identity.PathNameKey(state) + "\x00" + pin
	grants := make([]sandbox.Grant, 0, len(models))
	for _, model := range models {
		id, err := identity.FileKey(model)
		if err != nil {
			return nil, fmt.Errorf("the identity of %s: %w", model, err)
		}
		key += "\x00" + identity.PathNameKey(model) + "\x00" + id
		grants = append(grants, sandbox.Grant{Path: model, Access: sandbox.ReadExecute})
	}
	sum := sha256.Sum256([]byte(key))
	label := hex.EncodeToString(sum[:6])
	profile, err := sandbox.ProfileName(provider, provider, label)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(folder, 0o700); err != nil {
		return nil, err
	}
	manifest := filepath.Join(folder, label+".json")
	program := filepath.Join(root, Interpreter)
	sandboxMu.Lock()
	defer sandboxMu.Unlock()
	l, err := sandbox.Prepare(manifest, grants)
	switch {
	case err == nil:
		return reachesEngine(l, program)
	case errors.Is(err, sandbox.ErrBusy):
		// A build that stopped before it finished is taken back whole
		// (KIT-S5); Remove refuses while an engine runs in the sandbox.
		if _, rerr := sandbox.Remove(manifest, true); rerr != nil {
			return nil, errors.Join(err, rerr)
		}
	case errors.Is(err, sandbox.ErrNotInstalled), errors.Is(err, sandbox.ErrNotGranted):
	default:
		return nil, err
	}
	s, berr := sandbox.Begin(manifest, profile)
	if berr != nil {
		return nil, errors.Join(err, berr)
	}
	defer s.Close()
	if err := s.Grant(grants...); err != nil {
		return nil, err
	}
	if err := s.Commit(); err != nil {
		return nil, err
	}
	if l, err = sandbox.Prepare(manifest, grants); err != nil {
		return nil, err
	}
	return reachesEngine(l, program)
}

// reachesEngine keeps l when its container may read and run program through
// the program's own access list, and lets it go otherwise.
func reachesEngine(l *sandbox.Launch, program string) (*sandbox.Launch, error) {
	ok, err := sandbox.Reaches(program, l.SID, sandbox.ReadExecute)
	if err == nil && !ok {
		err = fmt.Errorf("the container may not read and run %s", program)
	}
	if err != nil {
		l.Close()
		return nil, err
	}
	return l, nil
}
