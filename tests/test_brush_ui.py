from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_brush_erase_control_is_present_and_wired() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert 'id="brushTypeBtn"' in html
    assert "brushTypeBtn.addEventListener('click', handleBrushTypeClick)" in js
    assert "brushErase = !brushErase" in js
