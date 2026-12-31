package eval

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/kunchenguid/no-mistakes/internal/agentcfg"
	"github.com/kunchenguid/no-mistakes/internal/types"
)

// Pi reports model and provider as separate fields, so a candidate spelled
// xai/grok-4.6 is served as model "grok-4.6" plus provider "xai".
const piReviewOutput = `{"findings":[],"risk_level":"low","risk_rationale":"clean","risk_scope":"source-or-external"}`

const piReviewToolResult = `{"type":"tool_execution_end","toolCallId":"final-1","toolName":"no_mistakes_output","isError":false,"result":{"terminate":true,"details":{"output":` + piReviewOutput + `}}}` + "\n"

const piServedGrok46Reply = `{"type":"message_end","message":{"role":"assistant","provider":"xai","model":"grok-4.6","stopReason":"toolUse","content":[{"type":"toolCall","id":"final-1","name":"no_mistakes_output","arguments":` + piReviewOutput + `}]}}` + "\n" + piReviewToolResult

const piServedMuseReply = `{"type":"message_end","message":{"role":"assistant","provider":"different-sidecar","model":"meta/muse-spark-1.3-contributor","stopReason":"toolUse","content":[{"type":"toolCall","id":"final-1","name":"no_mistakes_output","arguments":` + piReviewOutput + `}]}}` + "\n" + piReviewToolResult

func TestReplayPiModelIdentityComparison(t *testing.T) {
	ctx := context.Background()
	p, sourceDB, run, _, _ := setupCapturedRun(t, ctx)
	defer sourceDB.Close()

	fakeDir := t.TempDir()
	installFakePiJSONL(t, fakeDir, piServedGrok46Reply)
	t.Setenv("PATH", fakeDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	store, err := Open(p.EvalDir())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	if _, err := Capture(ctx, store, p, sourceDB, run.ID); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name          string
		model         string
		wantCompleted bool
	}{
		{name: "bare request", model: "grok-4.6", wantCompleted: true},
		{name: "qualified request", model: "xai/grok-4.6", wantCompleted: true},
		{name: "true mismatch", model: "openai/gpt-5", wantCompleted: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, evaluations, err := Replay(ctx, store, ReplayOptions{
				Set:       "all",
				Candidate: Candidate{Agent: types.AgentPi, Model: tt.model},
				Repeats:   1,
			})
			if len(evaluations) != 1 {
				t.Fatalf("evaluations = %#v", evaluations)
			}
			got := evaluations[0]
			if tt.wantCompleted {
				if err != nil {
					t.Fatalf("Replay: %v (evaluation=%#v)", err, got)
				}
				if got.Status != "completed" {
					t.Fatalf("status = %q error = %q, want completed", got.Status, got.Error)
				}
				return
			}
			if err == nil {
				t.Fatal("Replay succeeded, want a model-identity failure")
			}
			if got.Status == "completed" || !strings.Contains(got.Error, `candidate served model "grok-4.6", requested "openai/gpt-5"`) {
				t.Fatalf("evaluation = %#v, want the served/requested mismatch", got)
			}
		})
	}
}

func TestReplayPiAcceptsRequestedModelWithDifferentProviderSidecar(t *testing.T) {
	ctx := context.Background()
	p, sourceDB, run, _, _ := setupCapturedRun(t, ctx)
	defer sourceDB.Close()

	fakeDir := t.TempDir()
	installFakePiJSONL(t, fakeDir, piServedMuseReply)
	t.Setenv("PATH", fakeDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	store, err := Open(p.EvalDir())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	if _, err := Capture(ctx, store, p, sourceDB, run.ID); err != nil {
		t.Fatal(err)
	}

	const requested = "meta/muse-spark-1.3-contributor"
	_, evaluations, err := Replay(ctx, store, ReplayOptions{
		Set:       "all",
		Candidate: Candidate{Agent: types.AgentPi, Model: requested},
		Repeats:   1,
	})
	if err != nil {
		t.Fatalf("Replay: %v (evaluations=%#v)", err, evaluations)
	}
	if len(evaluations) != 1 {
		t.Fatalf("evaluations = %#v, want one persisted replay result", evaluations)
	}
	got := evaluations[0]
	if got.Status != "completed" || got.Model != "meta/muse-spark-1.3-contributor" {
		t.Fatalf("evaluation = %#v, want completed replay under the served model", got)
	}
	t.Logf("replay accepted requested model %q as served model %q with Pi provider sidecar %q; persisted status=%s", requested, got.Model, "different-sidecar", got.Status)
}

func installFakePiJSONL(t *testing.T, fakeDir, reply string) {
	t.Helper()
	path := filepath.Join(fakeDir, "pi")
	var script string
	if runtime.GOOS == "windows" {
		path += ".cmd"
		script = "@echo off\r\nif \"%1\"==\"--version\" (echo 0.99.1& exit /b 0)\r\nmore >nul\r\necho " + strings.ReplaceAll(strings.TrimSpace(reply), "\n", "\r\necho ") + "\r\n"
	} else {
		script = "#!/bin/sh\n[ \"$1\" = \"--version\" ] && { echo 0.99.1; exit 0; }\ncat >/dev/null\ncat <<'EOF'\n" + reply + "EOF\n"
	}
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
}

func TestReplayAntigravityModelIdentityAndIsolation(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the agy stand-in is a POSIX shell script")
	}
	ctx := context.Background()
	p, sourceDB, run, _, _ := setupCapturedRun(t, ctx)
	defer sourceDB.Close()

	fakeDir := t.TempDir()
	t.Setenv("AGY_TEST_DIR", fakeDir)
	t.Setenv("NM_HOME", p.Root())
	script := `#!/bin/sh
[ "$1" = "--version" ] && { echo 1.6.7; exit 0; }
printf '%s' "$NM_HOME" > "$AGY_TEST_DIR/nm_home"
cat >/dev/null
cat <<'EOF'
{"event":"init","conversation_id":"c1","init":{"model":"gemini-4-neon-high"}}
{"event":"result","result":{"conversation_id":"c1","status":"SUCCESS","structured_output":` + piReviewOutput + `}}
EOF
`
	if err := os.WriteFile(filepath.Join(fakeDir, "agy"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", fakeDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	store, err := Open(p.EvalDir())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	if _, err := Capture(ctx, store, p, sourceDB, run.ID); err != nil {
		t.Fatal(err)
	}

	for _, tt := range []struct {
		name          string
		model         string
		effort        agentcfg.Effort
		wantCompleted bool
	}{
		{name: "base id with effort", model: "gemini-4-neon", effort: agentcfg.EffortHigh, wantCompleted: true},
		{name: "suffixed id", model: "gemini-4-neon-high", wantCompleted: true},
		{name: "different effort", model: "gemini-4-neon", effort: agentcfg.EffortLow},
		{name: "different model", model: "gemini-4-hydrogen", effort: agentcfg.EffortHigh},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, evaluations, err := Replay(ctx, store, ReplayOptions{
				Set:       "all",
				Candidate: Candidate{Agent: types.AgentAntigravity, Model: tt.model, Effort: tt.effort},
				Repeats:   1,
			})
			if len(evaluations) != 1 {
				t.Fatalf("evaluations = %#v (err %v), want one", evaluations, err)
			}
			got := evaluations[0]
			if tt.wantCompleted && (err != nil || got.Status != "completed") {
				t.Fatalf("status = %q error = %q (err %v), want completed", got.Status, got.Error, err)
			}
			if !tt.wantCompleted && (err == nil || !strings.Contains(got.Error, `candidate served model "gemini-4-neon-high"`)) {
				t.Fatalf("evaluation = %#v (err %v), want a served-model mismatch", got, err)
			}
			home, err := os.ReadFile(filepath.Join(fakeDir, "nm_home"))
			if err != nil {
				t.Fatal(err)
			}
			if len(home) == 0 || string(home) == p.Root() {
				t.Fatalf("replayed agy ran with NM_HOME %q, want an isolated root", home)
			}
		})
	}
}
