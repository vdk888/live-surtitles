"""Operator page — GOTO widget port (v1) — source-level wiring tests.

The widget ports cockpit-mini's "GO TO CURRENT" button to the existing
`/operator` page with three extra pieces of feedback the operator needs
in production: a timer (since last match), a drift indicator (expected
vs current), and a preview of the line GOTO would jump to.

Spec: OPERATOR_PORT_V1_SPEC.md.

These tests assert source-level wiring (we read operator.html and look
for the IDs, classes, and JS wire fragments). We do NOT spin up a
headless browser — the existing test suite uses the same string-match
pattern (see test_step6_operator_ui.py::TestSourceWiring,
test_cockpit_mini_frontend.py).

What MUST NOT change (regression):
- The existing `updateExpectedIndicator(data)` function still exists
  (the widget is a SISTER call, not a replacement).
- The "Début" reset row, settings sliders, and current-display block
  are all still present.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

OPERATOR_HTML = ROOT / "operator.html"


# ─── Fixtures ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def operator_html() -> str:
    assert OPERATOR_HTML.exists(), (
        f"operator.html missing at {OPERATOR_HTML}"
    )
    return OPERATOR_HTML.read_text(encoding="utf-8")


# ─── 1. Widget block is present ─────────────────────────────────────

def test_widget_html_present_in_operator(operator_html: str):
    """The widget container must exist in the page with id='goto-widget'.
    Operator-port spec assertion #1."""
    assert 'id="goto-widget"' in operator_html, (
        "Expected <div id='goto-widget'> in operator.html — the GOTO "
        "widget container is missing. See OPERATOR_PORT_V1_SPEC.md."
    )


def test_widget_has_required_subelements(operator_html: str):
    """Five inner IDs make up the widget (per spec):
       goto-timer, goto-line-preview, goto-drift, goto-source, goto-btn-main.
    All must be present for the JS render path to work."""
    for child_id in (
        "goto-timer",
        "goto-line-preview",
        "goto-drift",
        "goto-source",
        "goto-btn-main",
    ):
        assert f'id="{child_id}"' in operator_html, (
            f"Widget sub-element id='{child_id}' missing — "
            f"updateGotoWidget() will not be able to render correctly."
        )


# ─── 2. Design-token reuse (no hardcoded colors) ────────────────────

def test_widget_uses_design_tokens(operator_html: str):
    """The widget CSS rules must reference the existing CSS variables
    (--bg, --surface, --border, --text, --text2, --green, --orange,
    --red, --violet) rather than hardcoding new colors. We assert that
    the .goto-widget block at minimum uses var(--surface) and at least
    one of the stress colors (--orange / --red)."""
    # Locate the goto-widget CSS section.
    assert ".goto-widget" in operator_html, "Missing .goto-widget CSS rule"
    # Token usage anywhere inside the file is fine — these are file-wide
    # style assertions. The widget styles must lean on the same vars
    # everything else does.
    for token in ("var(--surface)", "var(--border)", "var(--orange)", "var(--red)"):
        assert token in operator_html, (
            f"Expected design token {token} to be used somewhere in "
            f"operator.html (the GOTO widget should reuse the existing "
            f"palette). Found none."
        )


# ─── 3. Three stress states defined in CSS ──────────────────────────

def test_widget_three_stress_states(operator_html: str):
    """The widget escalates visually in three stages — calm, stretched,
    emergency — applied as classes on the .goto-widget container. CSS
    rules for each must exist."""
    for cls in (".calm", ".stretched", ".emergency"):
        # We look for a rule like ".goto-widget.calm {" or
        # ".goto-widget.calm " (selector). Joining is ".goto-widget" + cls.
        selector = f".goto-widget{cls}"
        assert selector in operator_html, (
            f"Expected CSS selector '{selector}' to define the {cls} "
            f"stress state of the GOTO widget."
        )


# ─── 4. JS guards & wire format ─────────────────────────────────────

def test_goto_btn_disabled_when_expected_seg_null(operator_html: str):
    """The button must be wired to disable when expected_seg is null
    (pre-anchor or empty broadcast). We look for the JS guard pattern
    that mirrors cockpit-mini's: `expected_seg === null` or
    `expected_seg == null` somewhere in the widget render path, AND
    `btn.disabled = !hasExpected` (or similar) must be assigned."""
    assert "expected_seg" in operator_html, (
        "JS path doesn't reference expected_seg — the widget can't "
        "know when to mute the button."
    )
    # Look for the disabling guard. We accept either === or == flavors,
    # and either explicit assignment or the equivalent !hasExpected idiom.
    has_null_guard = (
        "expected_seg === null" in operator_html
        or "expected_seg == null" in operator_html
    )
    has_disable_assignment = (
        "btn.disabled =" in operator_html
        or "disabled = !hasExpected" in operator_html
    )
    assert has_null_guard, (
        "Expected JS guard checking expected_seg null/undefined "
        "(operator can't fire GOTO when there's no anchor yet)."
    )
    assert has_disable_assignment, (
        "Expected the button's .disabled property to be set in the "
        "render path so the UI reflects whether GOTO is firing-ready."
    )


def test_goto_btn_sends_action_goto(operator_html: str):
    """Click handler must send {action: 'goto', index: <seg>} over WS,
    matching the existing protocol used by /cockpit-mini and the
    script-list per-segment click. The literal substring is what
    parses on the server side (handle_action / handle_message)."""
    assert "{ action: 'goto'" in operator_html or "{action: 'goto'" in operator_html, (
        "Expected the GOTO button to send {action:'goto', index:...} "
        "over the WebSocket — same wire format as cockpit-mini and "
        "the existing per-segment click handler."
    )


# ─── 5. Existing operator features are still intact (regression) ───

def test_existing_operator_features_intact(operator_html: str):
    """The widget is purely additive. The script-list, the subtitle
    display, the "Début (rien affiché)" reset row, and the settings
    sliders all must still be present in operator.html."""
    # Subtitle / current display block (top of body)
    assert "current-display" in operator_html, (
        "current-display block is missing — was the subtitle area "
        "accidentally removed?"
    )
    # Script list container
    assert 'id="segments-list"' in operator_html or 'id="script-view"' in operator_html, (
        "Script-list container ('segments-list' or 'script-view') is "
        "missing — operator can no longer click through scenes."
    )
    # The "Début" reset row (rendered by loadScript() in JS).
    assert "Début" in operator_html, (
        "The 'Début (rien affiché)' reset row literal was removed — "
        "operator lost the silent reset entry-point."
    )
    # Settings panel sliders (sample three of them)
    for slider_id in ("set-match", "set-fade", "set-font-scale"):
        assert f'id="{slider_id}"' in operator_html, (
            f"Settings slider id='{slider_id}' missing — the settings "
            f"panel was disturbed by the widget port."
        )


def test_existing_updateExpectedIndicator_unchanged(operator_html: str):
    """Per the spec, the new updateGotoWidget() function is added
    ALONGSIDE the existing updateExpectedIndicator() — not as a
    replacement. The old function (which feeds the tiny status-bar
    'Expected' entry) must still exist."""
    assert "function updateExpectedIndicator(" in operator_html, (
        "updateExpectedIndicator() function was removed or renamed — "
        "the GOTO widget should be ADDITIVE, not a replacement. The "
        "tiny 'Expected' status-bar entry depends on this function."
    )
    # And the widget update function must exist (mirrored assertion).
    assert "function updateGotoWidget(" in operator_html, (
        "updateGotoWidget() function is missing — the widget block "
        "exists but nothing populates it."
    )


# ─── 6. Backend wiring — seconds_since_last_match in payload ────────

def test_seconds_since_last_match_in_payload():
    """Backend regression: compute_cockpit_mini_payload exposes the new
    field the operator widget consumes. (Detailed semantics are tested
    in test_cockpit_mini_payload.py::TestSecondsSinceLastMatch — here
    we only assert the field is in the payload contract.)"""
    import server

    s = server.AppState()
    s.segments = [
        server.Segment(id=str(i), fr=f"f{i}", en=f"e{i}") for i in range(50)
    ]
    payload = server.compute_cockpit_mini_payload(s, now=100.0)
    assert "seconds_since_last_match" in payload, (
        "Backend payload is missing 'seconds_since_last_match' — the "
        "operator GOTO widget timer cannot render."
    )
