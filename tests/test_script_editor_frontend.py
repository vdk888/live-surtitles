"""Script Editor v1 — Phase 1 frontend (HTML/JS) source-level tests.

Spec: SCRIPT_EDITOR_V1_SPEC.md.

These checks read script-edit.html as text and assert the key UI
hooks the operator workflow depends on are present:
  - Required IDs (save button, cancel button, dirty counter)
  - Save button starts disabled (Phase 1: no edits = nothing to save)
  - Phase 2 buttons (diviser / fusionner) present but disabled
  - POST format uses /api/script/edit + edits[] / seg_idx / fr / en

Mirrors the source-wiring style used in test_step6_operator_ui.py
and test_cockpit_mini_frontend.py — fast, refactor-tolerant.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def html():
    return (ROOT / "script-edit.html").read_text(encoding="utf-8")


def test_script_edit_html_exists():
    assert (ROOT / "script-edit.html").exists(), \
        "script-edit.html missing from project root"


def test_html_has_save_button_with_id(html):
    assert 'id="btn-save"' in html, \
        "Save button must have id='btn-save'"


def test_html_has_dirty_counter(html):
    assert 'id="dirty-counter"' in html, \
        "Dirty counter must have id='dirty-counter'"


def test_html_has_annuler_button(html):
    # Either the visible label "Annuler" or its ID hook.
    assert 'id="btn-cancel"' in html, \
        "Cancel button must have id='btn-cancel'"
    assert "Annuler" in html, \
        "Cancel button must display 'Annuler' label"


def test_html_has_sauvegarder_label(html):
    assert "Sauvegarder" in html, \
        "Save button label 'Sauvegarder' missing"


def test_save_button_starts_disabled(html):
    # The save button must be disabled at page load (no dirty yet).
    # Either an explicit `disabled` attribute on the button OR a JS
    # initialiser that sets disabled=true; we accept both. Simpler
    # canonical form is the inline attribute.
    save_section = html
    # Find the line(s) with id="btn-save" and assert one has disabled.
    assert 'id="btn-save"' in save_section
    # Look for the disabled attribute in the same element.
    # Conservative approach: find the save button declaration and
    # assert it contains "disabled" within ~200 chars.
    idx = save_section.find('id="btn-save"')
    near = save_section[max(0, idx - 200):idx + 200]
    assert "disabled" in near, \
        "Save button must start disabled (Phase 1 = no edits at load)"


def test_cancel_button_starts_disabled(html):
    idx = html.find('id="btn-cancel"')
    assert idx > -1
    near = html[max(0, idx - 200):idx + 200]
    assert "disabled" in near, \
        "Cancel button must start disabled (no dirty edits at load)"


def test_post_format_sent_correctly(html):
    # JS must POST to /api/script/edit with body {edits: [...]} and
    # each edit must reference seg_idx / fr / en.
    assert "/api/script/edit" in html, \
        "Save handler must POST to /api/script/edit"
    assert "seg_idx" in html, \
        "Edit payload must include seg_idx field"
    # POST method explicitly mentioned (not GET).
    assert "POST" in html or "method: 'POST'" in html or \
        'method: "POST"' in html, \
        "Save handler must use POST method"


def test_phase2_buttons_disabled_in_phase1(html):
    # Both Phase 2 placeholders must be present AND disabled.
    assert "Diviser ici" in html, \
        "Phase 2 'Diviser ici' button placeholder missing"
    assert "Fusionner" in html, \
        "Phase 2 'Fusionner' button placeholder missing"
    # Both should have the disabled attribute. Look for the Diviser
    # element and assert its tag has `disabled`.
    di = html.find("Diviser ici")
    near_di = html[max(0, di - 300):di + 50]
    assert "disabled" in near_di, \
        "'Diviser ici' button must be disabled in Phase 1"
    fu = html.find("Fusionner")
    near_fu = html[max(0, fu - 300):fu + 50]
    assert "disabled" in near_fu, \
        "'Fusionner' button must be disabled in Phase 1"


def test_html_loads_script_json(html):
    # Page must read the live script from /script.json on mount.
    assert "/script.json" in html, \
        "script-edit.html must fetch /script.json to populate fields"


def test_html_handles_script_updated_ws(html):
    # WS subscriber must listen for 'script_updated' broadcasts.
    assert "script_updated" in html, \
        "WS handler must react to type:script_updated messages"
