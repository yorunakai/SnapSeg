# Polygon Shortcut and Asset Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a customizable `G` shortcut that toggles Polygon and Point modes, and ensure every frontend change receives a fresh CSS/JavaScript URL instead of leaving existing tabs on stale code.

**Architecture:** Extend the existing `shortcutSpecs` registry with one UI-only mode action and keep all keyboard dispatch inside the current shortcut pipeline. Render `index.html` through the existing FastAPI root endpoint, replacing the two local asset URLs with `st_mtime_ns` query versions and returning an explicit non-cacheable `HTMLResponse`; static-file resolution remains unchanged.

**Tech Stack:** Python 3, FastAPI, vanilla JavaScript, HTML, JSON locales, pytest, Node.js syntax checking, Playwright browser verification.

## Global Constraints

- Default shortcut is exactly `G`; pressing it in Polygon returns to Point, and pressing it in Point, Box, or Brush enters Polygon.
- Preserve every existing shortcut, including `P` for previous class.
- Keep the shortcut customizable through the existing Settings table and provide English and Traditional Chinese labels.
- Do not change Polygon geometry, Confirm/Save behavior, annotation data, exporters, output formats, dependencies, or initial Point mode.
- Return the root page with `Cache-Control: no-store` and version both `/web/styles.css` and `/web/app.js` from each file's `Path.stat().st_mtime_ns`.
- This workspace has no Git repository, so the commit steps normally required by the workflow are omitted.

---

## File Structure

- `tests/test_polygon_ui.py`: frontend shortcut, visible-help, locale, and documentation contract tests.
- `tests/test_frontend_asset_cache.py`: isolated root-route response and asset-version tests.
- `web/app.js`: Polygon toggle action, shortcut registration, and localized Shortcuts-panel binding.
- `web/index.html`: visible `G` shortcut row.
- `web/locales/en.json`: English Polygon shortcut labels.
- `web/locales/zh-TW.json`: Traditional Chinese Polygon shortcut labels.
- `interactive_web.py`: non-cacheable root response and timestamped asset URLs.
- `README.md`, `README.zh-TW.md`, `docs/controls.md`: user-facing shortcut documentation.

### Task 1: Polygon Shortcut Contract

**Files:**
- Modify: `tests/test_polygon_ui.py`
- Modify: `web/app.js:105-124, 214-282, 734-742`
- Modify: `web/index.html:257-270`
- Modify: `web/locales/en.json:78-90, 194-205`
- Modify: `web/locales/zh-TW.json:78-90, 194-205`

**Interfaces:**
- Consumes: `setMode(mode: string)`, `shortcutSpecs`, `applyI18n()`.
- Produces: `togglePolygonMode(): void`, shortcut action id `toggle_polygon`, DOM description id `scPolygon`, locale keys `shortcuts.polygon` and `shortcut_label.toggle_polygon`.

- [ ] **Step 1: Write the failing frontend contract test**

Extend `test_polygon_button_and_frontend_flow_are_wired()` with:

```python
    assert "id: 'toggle_polygon'" in js
    assert "default: 'G'" in js
    assert "handler: () => togglePolygonMode()" in js
    assert "function togglePolygonMode()" in js
    assert "if (polygonMode) setMode('point')" in js
    assert "else setMode('polygon')" in js
    assert 'class="skKey">G</span>' in html
    assert 'id="scPolygon"' in html
    assert "setText('scPolygon', 'shortcuts.polygon')" in js
```

Extend `test_polygon_copy_and_theme_tokens_exist_in_every_variant()` inside its locale loop with:

```python
        assert messages["shortcuts.polygon"]
        assert messages["shortcut_label.toggle_polygon"]
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py
```

Expected: FAIL because `toggle_polygon`, `togglePolygonMode()`, `scPolygon`, and both locale keys do not exist.

- [ ] **Step 3: Add the minimal shortcut implementation**

Add this entry immediately after `toggle_box` in `shortcutSpecs`:

```javascript
  { id: 'toggle_polygon', label: 'Toggle Polygon Mode', default: 'G', handler: () => togglePolygonMode() },
```

Add this function after `toggleBoxMode()`:

```javascript
function togglePolygonMode() {
  if (polygonMode) setMode('point');
  else setMode('polygon');
}
```

Add the visible help binding in `applyI18n()`:

```javascript
  setText('scPolygon', 'shortcuts.polygon');
```

Add this row after the Box shortcut in `web/index.html`:

```html
              <div><span class="skKey">G</span></div><div id="scPolygon" class="skDesc">Toggle polygon mode</div>
```

Add these English messages:

```json
  "shortcuts.polygon": "Toggle polygon mode",
  "shortcut_label.toggle_polygon": "Toggle Polygon Mode",
```

Add these Traditional Chinese messages:

```json
  "shortcuts.polygon": "切換多邊形模式",
  "shortcut_label.toggle_polygon": "切換多邊形模式",
```

- [ ] **Step 4: Run the focused test and verify GREEN**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py
node --check web\app.js
```

Expected: `2 passed` and Node exits with code 0.

### Task 2: Automatic Frontend Asset Refresh

**Files:**
- Create: `tests/test_frontend_asset_cache.py`
- Modify: `interactive_web.py:1631-1636`

**Interfaces:**
- Consumes: `web/index.html`, `web/styles.css`, `web/app.js`, `Path.stat().st_mtime_ns`.
- Produces: root endpoint returning `HTMLResponse` with `Cache-Control: no-store` and timestamped local asset URLs.

- [ ] **Step 1: Write the failing root-response test**

Create `tests/test_frontend_asset_cache.py`:

```python
from pathlib import Path
import re

from fastapi.responses import HTMLResponse

from interactive_web import build_app


ROOT = Path(__file__).resolve().parents[1]


def _root_endpoint():
    app = build_app(object())  # The root route does not access the annotation session.
    return next(route.endpoint for route in app.routes if getattr(route, "path", "") == "/")


def test_root_page_disables_cache_and_versions_local_assets() -> None:
    response = _root_endpoint()()

    assert isinstance(response, HTMLResponse)
    assert response.headers["cache-control"] == "no-store"
    html = response.body.decode("utf-8")
    css_version = (ROOT / "web" / "styles.css").stat().st_mtime_ns
    js_version = (ROOT / "web" / "app.js").stat().st_mtime_ns
    assert f'href="/web/styles.css?v={css_version}"' in html
    assert f'src="/web/app.js?v={js_version}"' in html
    assert len(re.findall(r"[?&]v=\d+", html)) == 2
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_frontend_asset_cache.py
```

Expected: FAIL because the root endpoint currently returns a plain string without cache headers or versioned URLs.

- [ ] **Step 3: Return a versioned non-cacheable HTML response**

Replace the root endpoint with:

```python
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = web_dir / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail=f"Missing frontend file: {html_path}")
        html = html_path.read_text(encoding="utf-8")
        for asset_name in ("styles.css", "app.js"):
            asset_path = web_dir / asset_name
            if not asset_path.exists():
                raise HTTPException(status_code=500, detail=f"Missing frontend file: {asset_path}")
            versioned_url = f"/web/{asset_name}?v={asset_path.stat().st_mtime_ns}"
            html = html.replace(f"/web/{asset_name}", versioned_url)
        return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})
```

- [ ] **Step 4: Run the focused test and verify GREEN**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_frontend_asset_cache.py
```

Expected: `1 passed`.

### Task 3: User Documentation

**Files:**
- Modify: `tests/test_polygon_ui.py`
- Modify: `README.md:65-73`
- Modify: `README.zh-TW.md:65-73`
- Modify: `docs/controls.md:15-34, 51-58`

**Interfaces:**
- Consumes: default `G` shortcut and Polygon/Point toggle behavior from Task 1.
- Produces: English and Traditional Chinese user instructions that match the interface.

- [ ] **Step 1: Write the failing documentation contract test**

Add:

```python
def test_polygon_shortcut_is_documented() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (ROOT / "README.zh-TW.md").read_text(encoding="utf-8")
    controls = (ROOT / "docs" / "controls.md").read_text(encoding="utf-8")

    assert "Press `G` to toggle Polygon and Point modes" in readme
    assert "按 `G` 可在多邊形與點選模式之間切換" in readme_zh
    assert "`G`: toggle Polygon / Point mode" in controls
```

- [ ] **Step 2: Run the documentation test and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py::test_polygon_shortcut_is_documented
```

Expected: FAIL because the three exact instructions are absent.

- [ ] **Step 3: Add the user instructions**

Add to the English Polygon section:

```markdown
- Press `G` to toggle Polygon and Point modes
```

Add to the Traditional Chinese Polygon section:

```markdown
- 按 `G` 可在多邊形與點選模式之間切換
```

Add to the Keyboard section in `docs/controls.md`:

```markdown
- `G`: toggle Polygon / Point mode
```

- [ ] **Step 4: Run the focused documentation test and verify GREEN**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py::test_polygon_shortcut_is_documented
```

Expected: `1 passed`.

### Task 4: Regression and Browser Verification

**Files:**
- Verify only: all modified files.

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: evidence that the button, keyboard toggle, asset refresh, syntax, backend, exporters, and packaging remain valid.

- [ ] **Step 1: Run syntax and compilation checks**

Run:

```powershell
node --check web\app.js
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m compileall -q interactive_web.py tests
```

Expected: both commands exit with code 0.

- [ ] **Step 2: Run the complete test suite**

Run outside the restricted sandbox because existing exporter tests create `tests/.tmp_tests`:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests
```

Expected: every test passes with no failures.

- [ ] **Step 3: Verify the live button and shortcut in a fresh browser**

Open `http://127.0.0.1:7861/` in a fresh Playwright session, then verify:

```text
1. Click Polygon: #modePolygonBtn has classes "modeBtn active pg".
2. Press G: #modePointBtn has classes "modeBtn active pb".
3. Press G again: #modePolygonBtn has classes "modeBtn active pg".
4. Browser console has no JavaScript errors.
```

The running Python process may still serve the pre-change root handler until restarted; unit tests verify the new cache headers/versioned URLs, while the fresh browser verifies the current static JavaScript behavior.

- [ ] **Step 4: Self-review the final diff**

Check that only the planned files changed, `G` has no duplicate default binding, asset URLs receive exactly one version parameter, and no Polygon/export behavior changed.
