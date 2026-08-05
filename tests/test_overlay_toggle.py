from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_overlay_toggle_is_wired_from_ui_to_frame_endpoint() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    backend = (ROOT / "interactive_web.py").read_text(encoding="utf-8")

    assert 'id="toggleOverlayBtn"' in html
    assert "toggleOverlayBtn.addEventListener('click', toggleOverlayVisibility)" in js
    assert "show_annotations=${showAnnotations ? 'true' : 'false'}" in js
    assert "id: 'toggle_overlay'" in js
    assert "default: 'Space'" in js
    assert "handler: () => toggleOverlayVisibility()" in js
    assert "id: 'next_arrow'" in js
    assert "default: 'ArrowRight'" in js
    assert "show_annotations: bool = True" in backend
    assert "show_annotations=show_annotations" in backend
