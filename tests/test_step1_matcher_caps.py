"""Step 1 tests — surfacing hardcoded matcher caps as operator-tunable sliders.

What Step 1 does:
- Adds `match_window_forward`, `match_window_backward`, `tier2_max_skip`,
  `tier2_min_no_match_streak` to PERSISTED_KEYS
- Wires `tier2_max_skip` through `embeddings.configure(max_skip=...)`
- Adds operator command handlers for all 4 keys (with bounds-checking)
- Adds 4 sliders to operator.html with proper integer formatting
- Exposes the 4 effective values in the welcome 'state' WebSocket payload

What MUST NOT change (regression guard):
- Default values match prior hardcoded values (15/3/6/3) so behavior is
  identical when the operator doesn't touch the sliders.
- `embeddings.configure()` still accepts threshold + min_no_match_streak
  with the same semantics.
- find_match() still uses CFG.get('match_window_forward', 15) — i.e. falls
  back to 15 even if config.json doesn't list the key.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


# ─── 1. embeddings.configure(max_skip=...) ──────────────────────────────────

class TestEmbeddingsConfigure:
    """Verify the new max_skip parameter on embeddings.configure() works
    and doesn't break the existing two parameters."""

    def setup_method(self):
        # Reset module-level globals to the documented defaults before each test.
        # (Tests run in arbitrary order; the previous test may have mutated.)
        # 2026-05-11 Step 3 reform: TIER2_MAX_SKIP default bumped 6→15.
        import embeddings as e
        e.TIER2_THRESHOLD = 0.72
        e.TIER2_MIN_NO_MATCH_STREAK = 3
        e.TIER2_MAX_SKIP = 15

    def test_default_max_skip_is_15(self):
        """2026-05-11 Step 3 reform: module-level default raised 6→15
        to match the new config baseline. Server still overrides this
        from CFG["tier2_max_skip"] at boot via configure()."""
        import embeddings as e
        assert e.TIER2_MAX_SKIP == 15

    def test_configure_max_skip_sets_global(self):
        import embeddings as e
        # Pick a non-default value (default is 15 post-Step 3) so the
        # assertion meaningfully proves configure() wrote the value.
        e.configure(max_skip=22)
        assert e.TIER2_MAX_SKIP == 22

    def test_configure_max_skip_none_keeps_current(self):
        """Passing max_skip=None must NOT reset the global to default."""
        import embeddings as e
        e.configure(max_skip=20)
        e.configure(max_skip=None)
        assert e.TIER2_MAX_SKIP == 20

    def test_configure_threshold_unchanged(self):
        """Existing parameter still works."""
        import embeddings as e
        e.configure(threshold=0.85)
        assert e.TIER2_THRESHOLD == 0.85

    def test_configure_min_no_match_streak_unchanged(self):
        """Existing parameter still works."""
        import embeddings as e
        e.configure(min_no_match_streak=5)
        assert e.TIER2_MIN_NO_MATCH_STREAK == 5

    def test_configure_all_three_at_once(self):
        """Calling with all three parameters should set all three independently."""
        import embeddings as e
        e.configure(threshold=0.80, min_no_match_streak=4, max_skip=12)
        assert e.TIER2_THRESHOLD == 0.80
        assert e.TIER2_MIN_NO_MATCH_STREAK == 4
        assert e.TIER2_MAX_SKIP == 12

    def test_configure_max_skip_coerces_to_int(self):
        """Operator may send a float (slider value); we should coerce."""
        import embeddings as e
        e.configure(max_skip=10.0)
        assert e.TIER2_MAX_SKIP == 10
        assert isinstance(e.TIER2_MAX_SKIP, int)


# ─── 2. config.json — defaults must match prior hardcoded values ────────────

class TestConfigDefaults:
    """The default values in config.json must match the prior hardcoded
    constants. Otherwise behavior changes for any deployment that doesn't
    update its config.json (= a regression by stealth)."""

    @pytest.fixture
    def config(self):
        with open(ROOT / "config.json", encoding="utf-8") as f:
            return json.load(f)

    def test_match_window_forward_default(self, config):
        assert config["match_window_forward"] == 15

    def test_match_window_backward_default(self, config):
        assert config["match_window_backward"] == 3

    def test_tier2_max_skip_default(self, config):
        # 2026-05-11 Step 3 matcher reform: bumped 6→15 to match Joris's
        # mental model (T2 reach = 15 from the start) and cover the most
        # common moderate-walk gap (7-9 segs per MATCHER_BASELINE_METRICS).
        assert config["tier2_max_skip"] == 15

    def test_tier2_min_no_match_streak_default(self, config):
        assert config["tier2_min_no_match_streak"] == 3


# ─── 3. server.py — text-level checks (avoid booting the full module) ──────

class TestServerSourceWiring:
    """Server.py imports onnxruntime/sounddevice/etc., too heavy to boot
    in a unit test. Instead we read the source and assert the wiring is
    in place: PERSISTED_KEYS, command handlers, welcome-state fields."""

    @pytest.fixture
    def server_src(self):
        return (ROOT / "server.py").read_text(encoding="utf-8")

    def test_persisted_keys_contains_new_sliders(self, server_src):
        # The PERSISTED_KEYS set should include all 4 new sliders.
        for key in ("match_window_forward", "match_window_backward",
                    "tier2_max_skip", "tier2_min_no_match_streak"):
            assert f'"{key}"' in server_src, (
                f"{key!r} missing from PERSISTED_KEYS — config.json won't "
                f"persist this value across server restarts."
            )

    def test_handler_exists_for_match_window_forward(self, server_src):
        assert 'elif key == "match_window_forward":' in server_src

    def test_handler_exists_for_match_window_backward(self, server_src):
        assert 'elif key == "match_window_backward":' in server_src

    def test_handler_exists_for_tier2_max_skip(self, server_src):
        assert 'elif key == "tier2_max_skip":' in server_src

    def test_handler_exists_for_tier2_min_no_match_streak(self, server_src):
        assert 'elif key == "tier2_min_no_match_streak":' in server_src

    def test_welcome_state_exposes_match_window_forward(self, server_src):
        assert '"match_window_forward":' in server_src

    def test_welcome_state_exposes_tier2_max_skip(self, server_src):
        assert '"tier2_max_skip":' in server_src

    def test_main_passes_max_skip_to_embeddings_configure(self, server_src):
        # The wiring at server startup must pass tier2_max_skip from CFG to
        # embeddings.configure(max_skip=...). Without this, the slider only
        # takes effect after first operator change, not at boot.
        assert 'max_skip=CFG.get("tier2_max_skip")' in server_src

    def test_find_match_still_uses_CFG_get_with_defaults(self, server_src):
        # find_match() reads the windows from CFG.get with fallback defaults.
        # If config.json is missing these keys, must fall back to 15/3 — same
        # as prior behavior. Regression guard.
        assert 'CFG.get("match_window_forward", 15)' in server_src
        assert 'CFG.get("match_window_backward", 3)' in server_src


# ─── 4. operator.html — text-level checks ──────────────────────────────────

class TestOperatorHTMLWiring:
    @pytest.fixture
    def html_src(self):
        return (ROOT / "operator.html").read_text(encoding="utf-8")

    def test_slider_match_window_forward_present(self, html_src):
        assert 'id="set-mw-fwd"' in html_src
        assert 'updateSetting(\'match_window_forward\'' in html_src

    def test_slider_match_window_backward_present(self, html_src):
        assert 'id="set-mw-bwd"' in html_src
        assert 'updateSetting(\'match_window_backward\'' in html_src

    def test_slider_tier2_max_skip_present(self, html_src):
        assert 'id="set-t2-max-skip"' in html_src
        assert 'updateSetting(\'tier2_max_skip\'' in html_src

    def test_slider_tier2_min_streak_present(self, html_src):
        assert 'id="set-t2-min-streak"' in html_src
        assert 'updateSetting(\'tier2_min_no_match_streak\'' in html_src

    def test_displaymap_includes_new_keys(self, html_src):
        # The displayMap dictionary must wire the new slider keys to their
        # readout elements — otherwise the value-label won't update.
        assert "'match_window_forward':" in html_src
        assert "'tier2_max_skip':" in html_src

    def test_int_formatting_includes_new_keys(self, html_src):
        # The integer-rendering branch in updateSetting() should list the
        # new keys, otherwise their readouts will show e.g. "15.00" not "15".
        assert "key === 'match_window_forward'" in html_src
        assert "key === 'tier2_max_skip'" in html_src

    def test_apply_matcher_cap_state_function_exists(self, html_src):
        # State sync handler exists so welcome-state values populate sliders.
        assert "function applyMatcherCapState" in html_src

    def test_message_handler_calls_apply_matcher_cap_state(self, html_src):
        # The message handler must actually call applyMatcherCapState on
        # incoming 'state' or 'setting' messages.
        assert "applyMatcherCapState(data)" in html_src

    # ── applyLang regression guard (caught by 2026-05-05 QA review) ──
    # operator.html applyLang() builds a positional `labelTexts` array and
    # writes it into `.setting-row label` elements by INDEX. Inserting a new
    # row in DOM without inserting the matching entry in labelTexts breaks
    # every label below the new row. This test guards against re-introducing
    # that class of bug.
    def test_lang_dict_has_matcher_cap_keys_en(self, html_src):
        # English LANG dict (search just inside the en: block — both keys must exist)
        # We assume LANG.en appears earlier in file than LANG.fr, and check that
        # all 4 keys are mentioned at all (good enough since they are required
        # in BOTH dicts, and the FR test below covers the FR side).
        for k in ("mwFwd:", "mwBwd:", "t2MaxSkip:", "t2MinStreak:"):
            assert k in html_src, f"Missing LANG key: {k}"

    def test_label_texts_array_includes_4_matcher_caps_in_order(self, html_src):
        # The labelTexts array drives applyLang's index-based label rewrite.
        # The 4 new keys MUST appear between t.tier2Threshold and t.minSpeech
        # to match the DOM order. Without this, every label below row 2 ends
        # up showing the wrong text.
        idx_tier2 = html_src.find("t.tier2Threshold,")
        idx_min_speech = html_src.find("t.minSpeech")
        idx_mw_fwd = html_src.find("t.mwFwd")
        idx_mw_bwd = html_src.find("t.mwBwd")
        idx_t2_max = html_src.find("t.t2MaxSkip")
        idx_t2_streak = html_src.find("t.t2MinStreak")
        # All 4 must be present
        assert idx_mw_fwd > 0, "labelTexts missing t.mwFwd"
        assert idx_mw_bwd > 0, "labelTexts missing t.mwBwd"
        assert idx_t2_max > 0, "labelTexts missing t.t2MaxSkip"
        assert idx_t2_streak > 0, "labelTexts missing t.t2MinStreak"
        # And they must sit between tier2Threshold and minSpeech in source
        # order (which mirrors array order)
        assert idx_tier2 < idx_mw_fwd < idx_mw_bwd < idx_t2_max < idx_t2_streak < idx_min_speech, (
            "labelTexts entries are not in the right positional order — "
            "applyLang() will mislabel sliders below row 2."
        )
