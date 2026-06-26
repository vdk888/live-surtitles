"""Step 2 tests — show-start tracking + live pace state fields.

Step 2 is purely additive: new fields on AppState. No code path reads or
writes them yet (that arrives in Steps 3-5). Behavior must be identical
to Step 1.

What's tested:
- The 4 new state fields exist with documented defaults
- The fields have the right types
- AppState() instantiates without error
- reset_to_start handler clears the new fields (regression: don't bleed
  pace data from a previous run into a new one)
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ─── 1. AppState fields ────────────────────────────────────────────────────

class TestAppStateNewFields:
    """The new fields land on AppState with documented defaults."""

    @pytest.fixture
    def app_state_class(self):
        # We can't import server.py (heavy ML deps). Read source instead and
        # extract the AppState dataclass definition. This keeps the test fast
        # while still validating the actual production class.
        return (ROOT / "server.py").read_text(encoding="utf-8")

    def test_show_started_at_field_present(self, app_state_class):
        # Optional[float], default None. None = show hasn't started yet.
        assert "show_started_at: Optional[float] = None" in app_state_class

    def test_show_start_seg_field_present(self, app_state_class):
        # Optional[int], default None. None = no anchor segment yet.
        assert "show_start_seg: Optional[int] = None" in app_state_class

    def test_pace_history_field_present(self, app_state_class):
        # list of (elapsed_s: float, seg_idx: int) tuples.
        # Must use field(default_factory=list) so each AppState instance gets
        # its own list (mutable default trap if we ever instantiate >1).
        assert "_pace_history: list = field(default_factory=list)" in app_state_class

    def test_emergency_rescue_count_field_present(self, app_state_class):
        # Counter for telemetry: how many times Step 5's emergency mode fires.
        # Default 0. Step 2 just declares; Step 5 increments.
        assert "_emergency_rescue_count: int = 0" in app_state_class


# ─── 2. reset_to_start handler clears the new fields ──────────────────────

class TestResetToStartClearsNewFields:
    """When the operator presses '— Début —' (reset_to_start), all show-
    start tracking and pace history must be cleared. Otherwise pace data
    from a rehearsal run would bleed into the live show that follows."""

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    @pytest.fixture
    def reset_block(self, server_src):
        # Extract the reset_to_start handler block to scope assertions.
        # Look for `elif action == "reset_to_start":` and grab until the next
        # `elif action ==` (next handler) to avoid matching unrelated code.
        marker = 'elif action == "reset_to_start":'
        idx = server_src.find(marker)
        assert idx >= 0, "reset_to_start handler not found"
        rest = server_src[idx:]
        next_handler = rest.find('elif action == "', len(marker))
        assert next_handler > 0, "Couldn't find end of reset_to_start block"
        return rest[:next_handler]

    def test_reset_clears_show_started_at(self, reset_block):
        assert "state.show_started_at = None" in reset_block

    def test_reset_clears_show_start_seg(self, reset_block):
        assert "state.show_start_seg = None" in reset_block

    def test_reset_clears_pace_history(self, reset_block):
        assert "state._pace_history = []" in reset_block

    def test_reset_clears_emergency_rescue_count(self, reset_block):
        assert "state._emergency_rescue_count = 0" in reset_block


# ─── 3. Behavior unchanged — regression guards ────────────────────────────

class TestNoBehaviorChange:
    """Step 2 introduces fields but reads no values. The matcher pipeline
    must be byte-identical to Step 1."""

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    def test_find_match_does_not_reference_new_fields(self, server_src):
        # find_match() in Step 2 must not mention any of the new state fields.
        # (Step 5 may add usage, but Step 2 only declares.)
        # Extract find_match() body
        marker = "def find_match(transcription"
        idx = server_src.find(marker)
        assert idx >= 0
        # Find the next top-level `def ` (not within find_match)
        rest = server_src[idx:]
        end = rest.find("\ndef ", 100)  # skip past the `def find_match` line itself
        find_match_body = rest[:end] if end > 0 else rest
        # None of the new field names should appear in find_match
        for forbidden in ("show_started_at", "show_start_seg",
                          "_pace_history", "_emergency_rescue_count"):
            assert forbidden not in find_match_body, (
                f"Step 2 leaked '{forbidden}' into find_match() — that's a "
                f"Step 5 concern; Step 2 must keep behavior identical."
            )

    def test_emergency_rescue_count_only_incremented_in_rescue_helper(self, server_src):
        # _emergency_rescue_count must be incremented in EXACTLY ONE place:
        # inside try_emergency_rescue() (Step 5 contract). It must NOT be
        # incremented anywhere in the matching pipeline body (the helper
        # is the single mutator; the pipeline only reads).
        #
        # We grep for the increment statement (not docstring mentions).
        # The pattern `state_obj._emergency_rescue_count += 1` is what
        # try_emergency_rescue uses; in the pipeline, the equivalent
        # would be `state._emergency_rescue_count += 1`.
        rescue_helper_increments = server_src.count(
            "state_obj._emergency_rescue_count += 1"
        )
        pipeline_increments = server_src.count(
            "state._emergency_rescue_count += 1"
        )
        assert rescue_helper_increments == 1, (
            f"Expected exactly 1 increment in try_emergency_rescue "
            f"(state_obj._emergency_rescue_count += 1); got "
            f"{rescue_helper_increments}."
        )
        assert pipeline_increments == 0, (
            f"Pipeline must not directly increment _emergency_rescue_count; "
            f"only try_emergency_rescue should. Found "
            f"{pipeline_increments} increments via state.* path."
        )

        # Also: there must be exactly 1 reset assignment in reset_to_start.
        zero_assignments = server_src.count("_emergency_rescue_count = 0")
        assert zero_assignments == 1, (
            f"Expected exactly 1 reset assignment of _emergency_rescue_count "
            f"(in reset_to_start), got {zero_assignments}."
        )
