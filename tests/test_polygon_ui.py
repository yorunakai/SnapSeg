import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def test_polygon_button_and_frontend_flow_are_wired() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert 'id="modePolygonBtn"' in html
    assert 'onclick="setMode(' not in html
    assert "modePointBtn.addEventListener('click', () => setMode('point'));" in js
    assert "modeBoxBtn.addEventListener('click', () => setMode('box'));" in js
    assert "modePolygonBtn.addEventListener('click', () => setMode('polygon'));" in js
    assert "modeBrushBtn.addEventListener('click', () => setMode('brush'));" in js
    assert "let polygonMode = false" in js
    assert "let polygonPoints = []" in js
    assert "function undoPolygonVertex()" in js
    assert "async function closePolygon()" in js
    assert "async function submitPolygon(points)" in js
    assert "fetch('/api/polygon'" in js
    assert "polygonPoints.pop()" in js
    assert "e.key === 'Escape' && polygonPoints.length" in js
    assert "const hasPolygonDraft = polygonPoints.length > 0" in js
    assert re.search(r"polygonMode\s*\?\s*t\('mode\.polygon'\)", js)
    assert "function canvasCssScale()" in js
    assert "viewScale * canvasCssScale()" in js
    assert "id: 'toggle_polygon'" in js
    assert "default: 'G'" in js
    assert "handler: () => togglePolygonMode()" in js
    assert "function togglePolygonMode()" in js
    assert "if (polygonMode) setMode('point')" in js
    assert "else setMode('polygon')" in js
    assert 'class="skKey">G</span>' in html
    assert 'id="scPolygon"' in html
    assert "setText('scPolygon', 'shortcuts.polygon')" in js
    assert "function renderPolygonVertex(point, scale)" in js
    assert "function renderPolygonCloseTarget(point, scale, hovered)" in js
    assert "for (const point of polygonPoints.slice(1)) renderPolygonVertex(point, scale);" in js
    assert "const closeTargetHovered = polygonPoints.length >= 3" in js
    assert "renderPolygonCloseTarget(polygonPoints[0], scale, closeTargetHovered);" in js
    assert "hovered ? 8.5 : 7.2" in js


def test_polygon_copy_and_theme_tokens_exist_in_every_variant() -> None:
    en = json.loads((ROOT / "web" / "locales" / "en.json").read_text(encoding="utf-8-sig"))
    zh = json.loads((ROOT / "web" / "locales" / "zh-TW.json").read_text(encoding="utf-8-sig"))
    for messages in (en, zh):
        assert messages["mode.polygon"]
        assert messages["tooltip.mode_polygon"]
        assert messages["polygon.hint"]
        assert messages["polygon.invalid"]
        assert messages["polygon.finish_first"]
        assert messages["shortcuts.polygon"]
        assert messages["shortcut_label.toggle_polygon"]

    tokens = {
        "--mode-active-polygon-bg",
        "--mode-active-polygon-text",
        "--canvas-polygon-stroke",
        "--canvas-polygon-fill",
        "--canvas-polygon-vertex-fill",
        "--canvas-polygon-vertex-line",
    }
    css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")
    assert all(token in css for token in tokens)
    for theme_path in (ROOT / "web" / "themes").glob("*.json"):
        theme = json.loads(theme_path.read_text(encoding="utf-8-sig"))
        assert tokens <= theme.keys(), theme_path.name


def test_polygon_canvas_hint_is_not_rendered() -> None:
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert "function renderPolygonHint(" not in js
    assert "renderPolygonHint();" not in js


def test_polygon_shortcut_is_documented() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (ROOT / "README.zh-TW.md").read_text(encoding="utf-8")
    controls = (ROOT / "docs" / "controls.md").read_text(encoding="utf-8")

    assert "Press `G` to toggle Polygon and Point modes" in readme
    assert "按 `G` 可在多邊形與點選模式之間切換" in readme_zh
    assert "`G`: toggle Polygon / Point mode" in controls
    assert "after closure, `U` discards the pending Polygon before confirmation" in readme
    assert "閉合後、確認前按 `U` 會取消整個待確認多邊形" in readme_zh
    assert "closed and unconfirmed: discard the entire pending Polygon" in controls
