package thenoise

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	engine "github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
)

// TestPackageManifestStatesTheProvider decodes the package's oa-engine.json
// with the provider kit's reader and checks its extensions and folder limit
// against what this provider implements.
func TestPackageManifestStatesTheProvider(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "package", "oa-engine.json"))
	if err != nil {
		t.Fatal(err)
	}
	manifest, err := engine.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(manifest.SupportedExtensions, SupportedExtensions()) {
		t.Fatalf("manifest extensions %v, provider implements %v", manifest.SupportedExtensions, SupportedExtensions())
	}
	if manifest.Limits == nil || manifest.Limits.InstallFolderMaxUtf16 != MaxEngineDirLength {
		t.Fatalf("manifest limits %+v, provider needs %d", manifest.Limits, MaxEngineDirLength)
	}
}
