"""Cockpit Mini v1 — frontend tests.

Source-level wiring tests for the new /cockpit-mini operator page. We
read the HTML and server.py text and assert key strings exist (mirrors
test_step6_operator_ui.py::TestSourceWiring style).

Spec: COCKPIT_MINI_V1_SPEC.md.

What this asserts:
  • The /cockpit-mini route is registered in server.py.
  • cockpit-mini.html exists at the expected path.
  • The three layout zones are present (current-line, charts, GOTO btn).
  • The page inherits the design tokens used by operator.html.
  • There are NO mock-only controls in the production page.
  • The GOTO button is wired to disable when expected_seg is null.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

SERVER_PY      = ROOT / "server.py"
COCKPIT_HTML   = ROOT / "cockpit-mini.html"
OPERATOR_HTML  = ROOT / "operator.html"
MOCK_HTML      = ROOT / "cockpit-mini-mock.html"


# ─── Fixtures ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def server_src() -> str:
    return SERVER_PY.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def cockpit_html() -> str:
    assert COCKPIT_HTML.exists(), (
        f"cockpit-mini.html missing at {COCKPIT_HTML}"
    )
    return COCKPIT_HTML.read_text(encoding="utf-8")


# ─── 1. Route registration ─────────────────────────────────────────

def test_route_registered(server_src: str):
    """server.py must register /cockpit-mini using the same no-cache
    pattern as /operator.html. We assert the literal route string
    appears AND it points at our HTML file."""
    assert '"/cockpit-mini"' in server_src, (
        "Expected explicit route '/cockpit-mini' in server.py "
        "(parallel to /operator.html registration)."
    )
    # The handler factory must resolve to cockpit-mini.html.
    assert '_no_cache_html_handler_factory("cockpit-mini.html")' in server_src, (
        "Expected /cockpit-mini route to be wired through "
        "_no_cache_html_handler_factory('cockpit-mini.html'). This "
        "mirrors how /operator.html is registered."
    )


def test_cockpit_mini_html_exists():
    assert COCKPIT_HTML.exists(), (
        f"cockpit-mini.html should exist at {COCKPIT_HTML}"
    )
    # Sanity: not empty.
    assert COCKPIT_HTML.stat().st_size > 1000, (
        "cockpit-mini.html looks suspiciously small; expected >1KB."
    )


# ─── 2. Three-zone layout ──────────────────────────────────────────

def test_html_contains_required_zones(cockpit_html: str):
    """Spec requires three vertical zones:
      A) current-line block (id='current-line')
      B) two SVG charts (one for confidence, one for forward reach)
      C) a GOTO button (id='goto-btn')
    """
    # Zone A: current-line block.
    assert 'id="current-line"' in cockpit_html, (
        "Zone A: missing element with id='current-line' (the prev/"
        "current/next line block)."
    )
    # Zone B: two charts. Look for the expected chart container ids.
    assert 'id="chart-conf"' in cockpit_html, (
        "Zone B: missing confidence chart container (id='chart-conf')."
    )
    assert 'id="chart-reach"' in cockpit_html, (
        "Zone B: missing forward-reach chart container (id='chart-reach')."
    )
    # Each chart must contain an <svg> element.
    assert cockpit_html.count("<svg") >= 2, (
        "Zone B: expected at least two <svg> elements (one per chart)."
    )
    # Zone C: GOTO button.
    assert 'id="goto-btn"' in cockpit_html, (
        "Zone C: missing GOTO button (id='goto-btn')."
    )


def test_charts_have_now_line_and_axis(cockpit_html: str):
    """Each chart must have a vertical NOW dashed line (mock parity)."""
    # The mock uses class='now-line' twice (once per chart).
    assert cockpit_html.count('class="now-line"') >= 2, (
        "Expected at least two 'now-line' elements (one per chart). "
        "These render the dashed vertical NOW separator at center."
    )


def test_charts_have_tier_tinted_gradients(cockpit_html: str):
    """Spec calls for faint tier-tinted gradient backgrounds. Mock uses
    linearGradient defs with green→red on confidence and red→green on
    reach."""
    assert 'id="conf-grad"' in cockpit_html, (
        "Confidence chart should declare a linearGradient (id='conf-grad')."
    )
    assert 'id="reach-grad"' in cockpit_html, (
        "Reach chart should declare a linearGradient (id='reach-grad')."
    )


# ─── 3. Design tokens ──────────────────────────────────────────────

def test_html_uses_design_tokens(cockpit_html: str):
    """The page must reuse the same CSS custom properties operator.html
    declares, so visual consistency is preserved when tokens evolve."""
    required_tokens = [
        "--bg",
        "--surface",
        "--border",
        "--text",
        "--text2",
        "--green",
        "--yellow",
        "--red",
        "--violet",
    ]
    for token in required_tokens:
        assert token in cockpit_html, (
            f"Design token {token!r} missing from cockpit-mini.html. "
            "Inherit the same vars operator.html declares for a "
            "consistent look."
        )


# ─── 4. No mock-only controls leak into production ─────────────────

def test_no_mock_controls_in_production_html(cockpit_html: str):
    """The mock has 'mock controls' (simulate match / cascade / replay)
    — those MUST NOT appear in the production cockpit page."""
    lower = cockpit_html.lower()
    assert "mock controls" not in lower, (
        "Found 'mock controls' in cockpit-mini.html — those are "
        "dev-only and live in cockpit-mini-mock.html, not production."
    )
    # Also assert none of the mock-only function names leaked over.
    for fn in ("forceMatch", "forceCascade", "forceShowDeath"):
        assert fn not in cockpit_html, (
            f"Mock-only function {fn!r} should not be in production html."
        )


# ─── 5. GOTO button disabled when expected_seg is null ─────────────

def test_goto_button_disabled_when_expected_seg_null(cockpit_html: str):
    """Spec: the GOTO button is greyed out and disabled when
    expected_seg is null. We verify two things:
      a) There is gating logic referencing expected_seg being null/undefined.
      b) The button has a `disabled` attribute set initially or has
         `gotoBtn.disabled = true` somewhere in the JS.
    Either of these is enough to satisfy the contract."""
    # The script must explicitly check expected_seg's nullity.
    assert re.search(
        r"expected_seg\s*(==\s*null|===?\s*null|\?\?)",
        cockpit_html,
    ) or "expected_seg == null" in cockpit_html, (
        "GOTO gating must reference expected_seg being null/undefined "
        "(spec: 'Greyed out and disabled when expected_seg === null')."
    )
    # The button must end up disabled at some point.
    has_initial_disabled = re.search(
        r'<button[^>]*id="goto-btn"[^>]*\bdisabled\b',
        cockpit_html,
    )
    has_runtime_disabled = (
        "gotoBtn.disabled" in cockpit_html
        or "goto-btn" in cockpit_html and ".disabled = true" in cockpit_html
    )
    assert has_initial_disabled or has_runtime_disabled, (
        "Expected the GOTO button to be marked `disabled` initially "
        "OR set to disabled at runtime when expected_seg is null."
    )


def test_goto_button_sends_goto_action(cockpit_html: str):
    """The button must send {action: 'goto', index: <expected_seg>}
    over the WS — the existing operator protocol. Spec mentions
    {type:'goto', ...} but the server-side handle_operator_command
    keys on `action`, so we mirror the working operator pattern."""
    # The click handler must send a goto message referencing
    # expected_seg as the index.
    assert re.search(
        r'action["\']?\s*:\s*["\']goto["\']',
        cockpit_html,
    ), (
        "Expected the GOTO click handler to send {action: 'goto', ...}. "
        "This matches server.py handle_operator_command protocol."
    )
    assert "expected_seg" in cockpit_html, (
        "Expected click handler to reference expected_seg as the goto "
        "target."
    )


# ─── 6. WebSocket / buffer plumbing ────────────────────────────────

def test_ws_consumes_expected_broadcast(cockpit_html: str):
    """The page must read the same type:expected broadcast the operator
    page already consumes — that's the channel the backend now uses to
    deliver compute_cockpit_mini_payload fields."""
    assert re.search(r'data\.type\s*===\s*["\']expected["\']', cockpit_html), (
        "Expected the WS handler to listen for data.type === 'expected'."
    )
    # Reads the new fields the backend broadcasts.
    for field in ("min_confidence_now", "forward_reach_now",
                  "tier", "current_seg", "expected_seg",
                  "matched_recently"):
        assert field in cockpit_html, (
            f"Frontend should reference broadcast field {field!r} "
            "(merged into type:expected by compute_cockpit_mini_payload)."
        )


def test_buffer_trim_logic_is_bounded(cockpit_html: str):
    """A 1-hour show must NOT leak memory. The page keeps a rolling
    buffer of past ticks; we assert there's a trim loop that pops old
    entries based on a time window."""
    # Look for a while-shift trim pattern (PAST_S + safety margin).
    assert re.search(
        r"while\s*\([^)]*buffer\.length[^)]*\)\s*\{\s*buffer\.shift",
        cockpit_html,
    ) or re.search(r"buffer\.shift\(\s*\)", cockpit_html), (
        "Expected a buffer-trim loop (`buffer.shift()` driven by a "
        "time-window check). Without trimming, a 1h show with ~0.5Hz "
        "broadcasts would grow the buffer unbounded — explicit memory "
        "leak per spec."
    )


def test_y_inversion_explained_in_code(cockpit_html: str):
    """Joris explicitly asked for inverted Y on confidence — the code
    must make the inversion visible (not just implement it). We require
    a comment that mentions 'INVERTED' (or 'inverted') near the y-axis
    setup so future maintainers don't 'fix' it back to normal."""
    lower = cockpit_html.lower()
    assert "inverted" in lower or "y inverted" in lower, (
        "Expected an explicit 'INVERTED' comment near the confidence "
        "Y-axis logic. Joris requested this orientation deliberately; "
        "without a flag in the code, someone will 'fix' it back."
    )


# ─── 7. Operator page is unchanged ────────────────────────────────

def test_operator_html_still_present():
    """We must not have replaced /operator — it stays as the fallback."""
    assert OPERATOR_HTML.exists(), (
        "operator.html should remain in place; cockpit-mini co-exists, "
        "doesn't replace."
    )


def test_mock_html_unchanged():
    """The mock is the locked visual reference per the implementation
    brief. We don't enforce content equality (someone might tweak it
    deliberately someday), but we do require it still exists."""
    assert MOCK_HTML.exists(), (
        "cockpit-mini-mock.html should remain — it's the locked visual "
        "reference."
    )


# ─── 8. v2 — forecast extrapolation wiring ─────────────────────────

def test_projectAtStreak_helper_present(cockpit_html: str):
    """The pure mirror of server-side dynamic_tier* math must exist —
    it's the forecast's whole engine. Spec: COCKPIT_MINI_V1_SPEC.md
    (v2 section)."""
    assert re.search(r"function\s+projectAtStreak\s*\(", cockpit_html), (
        "Expected a `projectAtStreak(streak, gates)` JS helper that "
        "mirrors server.py's dynamic_tier2_max_skip / dynamic_tier3_bounds."
    )
    # The three branches (T1/T2/T3) must each appear in the function.
    for tier in ("tier1", "tier2", "tier3"):
        assert f'tier: "{tier}"' in cockpit_html, (
            f"projectAtStreak must return a {tier!r} branch."
        )


def test_forecast_paths_present(cockpit_html: str):
    """The v2 SVG additions: dotted forecast paths on each chart. The
    mock has these IDs and the production page must mirror them."""
    assert 'id="conf-future"' in cockpit_html, (
        "Confidence chart should declare a dotted future path "
        "(id='conf-future')."
    )
    assert 'id="reach-future"' in cockpit_html, (
        "Reach chart should declare a dotted future path "
        "(id='reach-future')."
    )
    # And the future-path CSS class must exist (dashed stroke + 0.4 opacity).
    assert re.search(r"\.future-path\s*\{", cockpit_html), (
        "Expected a .future-path CSS class for the dotted forecast styling."
    )
    assert "stroke-dasharray" in cockpit_html, (
        "Forecast path must use stroke-dasharray (dotted treatment, spec)."
    )


def test_tier_transition_guide_logic_present(cockpit_html: str):
    """When a tier transition occurs in the forecast window, render a
    1px guide in the DESTINATION tier's colour. The source must
    reference that destination-tier colour switch."""
    # CSS: future-guide must have per-tier colour rules.
    for tier in ("tier1", "tier2", "tier3"):
        assert re.search(
            rf'\.future-guide\[data-tier=["\']{tier}["\']\]',
            cockpit_html,
        ), f"Missing .future-guide[data-tier={tier!r}] colour rule."
    # JS: a future-guide line must be emitted with the destination tier.
    assert "future-guide" in cockpit_html, (
        "JS must emit <line class='future-guide' ...> for tier flips."
    )
    # The data-tier attribute on the emitted line must come from the
    # PROJECTED (destination) tier — not the current tier.
    assert re.search(
        r'data-tier=["\']?\$\{proj\.tier\}',
        cockpit_html,
    ), (
        "Forecast guides must be coloured by the DESTINATION tier "
        "(`proj.tier`), per spec ('1px tier-color stripe' at the flip)."
    )


def test_v2_payload_fields_consumed(cockpit_html: str):
    """The client must read the v2 payload fields the server now ships
    (no_match_count, tier2_gate, tier3_gate, tick_estimate_s)."""
    for field in ("no_match_count", "tier2_gate", "tier3_gate",
                  "tick_estimate_s"):
        assert field in cockpit_html, (
            f"Frontend must consume the v2 broadcast field {field!r} "
            "(merged into type:expected by compute_cockpit_mini_payload)."
        )


def test_start_end_of_show_placeholders(cockpit_html: str):
    """v2 polish: explicit bookends instead of dangling em-dashes when
    the operator is at seg 0 or the last segment."""
    assert "— start of show —" in cockpit_html, (
        "Expected '— start of show —' placeholder in the prev-line slot "
        "when curIdx <= 0."
    )
    assert "— end of show —" in cockpit_html, (
        "Expected '— end of show —' placeholder in the next-line slot "
        "when curIdx is the last segment."
    )


def test_dynamic_tier_math_documented(cockpit_html: str):
    """Architecture B (Joris) duplicates dynamic_tier* math client-side
    for smooth between-broadcast updates. A maintainer comment must
    flag the mirroring contract so server changes don't silently
    diverge from the forecast."""
    # Look for an explicit MAINTAINERS callout near the constants.
    assert re.search(
        r"MAINTAINERS|maintainers|MIRROR\s+server\.py",
        cockpit_html,
    ), (
        "Expected a maintainer-targeted comment warning that the v2 "
        "constants and projectAtStreak math MIRROR server.py and must "
        "be updated together. Spec: 'A clear comment block flags this'."
    )
    # And the comment must name the server-side functions whose math
    # is being mirrored — otherwise the warning is vague to the reader.
    assert "dynamic_tier" in cockpit_html, (
        "Mirror comment should name `dynamic_tier*` (server.py) so the "
        "warning is actionable."
    )
