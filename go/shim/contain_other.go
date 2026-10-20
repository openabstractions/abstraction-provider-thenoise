//go:build !windows

package shim

import (
	"errors"

	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
)

// Contain has no AppContainer to prepare off Windows, where the provider
// starts no engine.
func Contain(provider, root, state, pin, folder string, models []string) (*sandbox.Launch, error) {
	return nil, errors.New("this platform has no engine sandbox")
}
