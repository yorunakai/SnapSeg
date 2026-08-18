# Polygon Annotation Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a native Polygon tool that rasterizes user-clicked vertices into SnapSeg's existing unconfirmed mask workflow and exports through the current Save pipeline.

**Architecture:** Keep open polygon vertices entirely in `web/app.js` so each click renders locally without contacting SAM or the server. Send one vertex list to `/api/polygon` only when the polygon closes; `AnnotatorSession.set_polygon()` validates and rasterizes it into `current_mask`, after which Confirm, Brush refinement, autosave, and exporters reuse existing paths.

**Tech Stack:** Python 3.10+, FastAPI, Pydantic, NumPy, OpenCV, browser Canvas 2D, vanilla JavaScript, pytest.

## Global Constraints

- Keep Point as the initial mode; Polygon is selected from a new mode button.
- Preserve shortcuts: `Enter` confirms without writing the final export bundle (normal autosave may run), while `S` confirms the current mask when needed and saves.
- Closing a polygon creates only an unconfirmed red mask preview; it never auto-confirms.
- Open-vertex clicks are local Canvas operations and must not call SAM or a backend endpoint.
- Polygon masks must use existing autosave, mask PNG, COCO JSON, YOLO segmentation, YOLO bbox, and dataset packaging paths.
- New UI text must exist in `web/locales/en.json` and `web/locales/zh-TW.json`.
- New UI colors must be CSS variables mirrored in every `web/themes/*.json` theme.
- Do not add dependencies, model checkpoints, or generated annotation outputs.
- This checkout has no `.git` directory, so task checkpoints use tests and file review instead of commits.

---

## File Map

- `interactive_web.py`: polygon request models, mask-source types, rasterization/session mutation, and `/api/polygon`.
- `tests/test_polygon_mode.py`: backend validation, rasterization, confirmation source, Brush rollback, and endpoint tests.
- `web/index.html`: Polygon mode button.
- `web/app.js`: transient vertices, local drawing, close/undo/cancel behavior, API submission, and mode state.
- `web/styles.css`: Polygon active-state and Canvas color tokens.
- `web/themes/dark.json`, `web/themes/Graphite.json`, `web/themes/Fog.json`, `web/themes/Soft.json`: theme values for Polygon controls and drawing.
- `web/locales/en.json`, `web/locales/zh-TW.json`: Polygon labels, tooltip, hint, and validation text.
- `tests/test_polygon_ui.py`: static UI wiring and theme/locale coverage.
- `README.md`, `README.zh-TW.md`, `docs/controls.md`: user workflow and mouse/keyboard documentation.

---

### Task 1: Rasterize Polygon Vertices Into the Existing Current Mask

**Files:**
- Create: `tests/test_polygon_mode.py`
- Modify: `interactive_web.py:105-124`
- Modify: `interactive_web.py:147-153`
- Modify: `interactive_web.py:206-213`
- Modify: `interactive_web.py:581-594`
- Modify: `interactive_web.py:1077-1108`
- Modify: `interactive_web.py:1114-1190`
- Modify: `interactive_web.py:1632-1664`

**Interfaces:**
- Produces: `PolygonPointIn(x: float, y: float)` and `PolygonIn(points: list[PolygonPointIn])`.
- Produces: `AnnotatorSession.set_polygon(points: list[tuple[float, float]]) -> bool`.
- Produces: `POST /api/polygon` returning the normal session-state JSON or HTTP 400 for invalid geometry.
- Extends: `MaskSource` to `Literal["box_prompt", "mask_auto", "polygon", "brush"]`.

- [ ] **Step 1: Write focused failing tests for rasterization and validation**

Create `tests/test_polygon_mode.py` with a minimal session factory and these assertions:

```python
from pathlib import Path
import threading

import numpy as np
import pytest
from fastapi import HTTPException

from interactive_web import AnnotatorSession, ImageSessionState, PolygonIn, build_app


def make_session(width: int = 20, height: int = 16) -> AnnotatorSession:
    session = AnnotatorSession.__new__(AnnotatorSession)
    image_path = Path("polygon_sample.png")
    session.images = [image_path]
    session.current_idx = 0
    session.class_idx = 0
    session.class_list = ["S"]
    session.base_bgr = np.zeros((height, width, 3), dtype=np.uint8)
    session.states = {str(image_path): ImageSessionState(instances=[])}
    session.points = [(2.0, 2.0)]
    session.point_labels = [1]
    session.current_box = (1.0, 1.0, 4.0, 4.0)
    session.sam_mask = np.ones((height, width), dtype=np.uint8)
    session.current_mask = None
    session.current_mask_source = None
    session.current_brush_radius = None
    session._last_brush_xy = None
    session._last_brush_erase = None
    session._brush_base_mask = None
    session._brush_base_source = None
    session._brush_undo_stack = []
    session._brush_stroke_active = False
    session.last_score = 0.0
    session.last_latency_ms = 0.0
    session._write_autosave_if_dirty = lambda: None
    return session


def test_set_polygon_rasterizes_and_replaces_prompt_state() -> None:
    session = make_session()

    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])

    assert session.current_mask is not None
    assert session.current_mask.dtype == np.uint8
    assert session.current_mask[5, 5] == 1
    assert session.current_mask[0, 0] == 0
    assert session.current_mask_source == "polygon"
    assert session.last_score == 1.0
    assert session.points == []
    assert session.point_labels == []
    assert session.current_box is None
    assert session.sam_mask is None


def test_set_polygon_clamps_coordinates_and_ignores_consecutive_duplicates() -> None:
    session = make_session(width=10, height=8)

    assert session.set_polygon([(-4, -3), (-4, -3), (30, -3), (30, 30), (-4, 30)])

    assert session.current_mask is not None
    assert session.current_mask.shape == (8, 10)
    assert np.all(session.current_mask == 1)


def test_set_polygon_rejects_invalid_geometry_without_changing_current_mask() -> None:
    session = make_session()
    original = np.zeros((16, 20), dtype=np.uint8)
    original[1, 1] = 1
    session.current_mask = original.copy()
    session.current_mask_source = "mask_auto"

    assert not session.set_polygon([(1, 1), (4, 4)])
    assert np.array_equal(session.current_mask, original)
    assert session.current_mask_source == "mask_auto"

    assert not session.set_polygon([(1, 1), (4, 4), (8, 8)])
    assert np.array_equal(session.current_mask, original)
    assert session.current_mask_source == "mask_auto"


def test_polygon_confirms_with_polygon_source_and_brush_undo_restores_it() -> None:
    session = make_session()
    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])
    polygon_mask = session.current_mask.copy()

    assert session.brush(5, 5, 2, erase=True)
    assert session.current_mask_source == "brush"
    session._brush_stroke_active = False
    session.do_action("undo")
    assert session.current_mask_source == "polygon"
    assert np.array_equal(session.current_mask, polygon_mask)

    assert session.confirm()
    assert session.states[str(session.current_image)].instances[0].bbox_source == "polygon"


class EndpointSession:
    def __init__(self, accept: bool) -> None:
        self.lock = threading.Lock()
        self.accept = accept
        self.received: list[tuple[float, float]] | None = None

    def set_polygon(self, points: list[tuple[float, float]]) -> bool:
        self.received = points
        return self.accept

    def state(self) -> dict:
        return {"ready": True, "has_mask": self.accept}


def test_polygon_endpoint_forwards_points_and_rejects_invalid_geometry() -> None:
    accepted = EndpointSession(accept=True)
    accepted_app = build_app(accepted)
    accepted_endpoint = next(
        route.endpoint for route in accepted_app.routes if getattr(route, "path", "") == "/api/polygon"
    )
    response = accepted_endpoint(
        PolygonIn(points=[{"x": 1, "y": 2}, {"x": 8, "y": 2}, {"x": 4, "y": 9}])
    )
    assert response.status_code == 200
    assert accepted.received == [(1.0, 2.0), (8.0, 2.0), (4.0, 9.0)]

    rejected = EndpointSession(accept=False)
    rejected_app = build_app(rejected)
    rejected_endpoint = next(
        route.endpoint for route in rejected_app.routes if getattr(route, "path", "") == "/api/polygon"
    )
    with pytest.raises(HTTPException) as exc_info:
        rejected_endpoint(
            PolygonIn(points=[{"x": 1, "y": 1}, {"x": 2, "y": 2}, {"x": 3, "y": 3}])
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Polygon must contain at least three non-collinear points."
```

- [ ] **Step 2: Run the new tests and verify the expected failure**

Run:

```powershell
pytest -q tests/test_polygon_mode.py
```

Expected: collection or test failure because `set_polygon`, polygon request models, and `/api/polygon` do not exist yet.

- [ ] **Step 3: Add shared mask-source types and request models**

In `interactive_web.py`, import `TypeAlias`, define the shared source type, and use it everywhere source state is stored:

```python
from typing import Literal, TypeAlias

MaskSource: TypeAlias = Literal["box_prompt", "mask_auto", "polygon", "brush"]
BrushBaseSource: TypeAlias = Literal["box_prompt", "mask_auto", "polygon"]


class PolygonPointIn(BaseModel):
    x: float
    y: float


class PolygonIn(BaseModel):
    points: list[PolygonPointIn]
```

Update `InstanceRecord.bbox_source`, `current_mask_source`, `_brush_base_source`, and the brush undo-stack tuple to use these aliases. Add `"polygon"` to the autosave restoration whitelist. When Brush captures its base source, retain `polygon`:

```python
self._brush_base_source = src if src in {"box_prompt", "mask_auto", "polygon"} else None
```

- [ ] **Step 4: Implement the minimal validated session mutation**

Add this public method beside `set_box()`:

```python
def set_polygon(self, points: list[tuple[float, float]]) -> bool:
    if not self.has_images or self.base_bgr is None:
        return False
    h, w = self.base_bgr.shape[:2]
    cleaned: list[tuple[int, int]] = []
    for x_raw, y_raw in points:
        x = int(max(0, min(w - 1, round(float(x_raw)))))
        y = int(max(0, min(h - 1, round(float(y_raw)))))
        if not cleaned or cleaned[-1] != (x, y):
            cleaned.append((x, y))
    if len(cleaned) > 1 and cleaned[-1] == cleaned[0]:
        cleaned.pop()
    if len(set(cleaned)) < 3:
        return False
    contour = np.asarray(cleaned, dtype=np.int32).reshape((-1, 1, 2))
    if abs(float(cv2.contourArea(contour))) < 1.0:
        return False
    target = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(target, [contour], color=1, lineType=cv2.LINE_8)
    if not np.any(target):
        return False

    self.points.clear()
    self.point_labels.clear()
    self.current_box = None
    self.sam_mask = None
    self.current_mask = target
    self.current_mask_source = "polygon"
    self.current_brush_radius = None
    self._last_brush_xy = None
    self._last_brush_erase = None
    self._brush_base_mask = None
    self._brush_base_source = None
    self._brush_undo_stack.clear()
    self._brush_stroke_active = False
    self.last_score = 1.0
    self.last_latency_ms = 0.0
    self._image_state().is_dirty = True
    return True
```

This validates into local variables before mutating session state, so rejected polygons preserve the existing mask.

- [ ] **Step 5: Add the locked API endpoint**

Place the endpoint beside `/api/box`:

```python
@app.post("/api/polygon")
def api_polygon(data: PolygonIn) -> JSONResponse:
    points = [(float(point.x), float(point.y)) for point in data.points]
    with session.lock:
        if not session.set_polygon(points):
            raise HTTPException(
                status_code=400,
                detail="Polygon must contain at least three non-collinear points.",
            )
        out = session.state()
    return JSONResponse(out)
```

- [ ] **Step 6: Run backend tests and the existing suite**

Run:

```powershell
pytest -q tests/test_polygon_mode.py
pytest -q
python -m compileall -q main.py interactive_web.py src
```

Expected: Polygon tests pass, the full pytest suite passes, and compileall exits with code 0 and no output.

- [ ] **Step 7: Review the Task 1 checkpoint**

Confirm that `rg -n 'polygon|MaskSource|api_polygon' interactive_web.py tests/test_polygon_mode.py` shows the new source in autosave restore, both Brush base-source assignments, `set_polygon`, and the endpoint. Confirm no files under `outputs/` or `autosave/` were created.

---

### Task 2: Add Responsive Polygon Drawing and Close/Undo/Cancel Controls

**Files:**
- Create: `tests/test_polygon_ui.py`
- Modify: `web/index.html:104-109`
- Modify: `web/app.js:23-80`
- Modify: `web/app.js:278-305`
- Modify: `web/app.js:657-720`
- Modify: `web/app.js:760-830`
- Modify: `web/app.js:1001-1040`
- Modify: `web/app.js:1043-1090`
- Modify: `web/app.js:1258-1410`
- Modify: `web/styles.css:50-56`
- Modify: `web/styles.css:253-276`
- Modify: `web/themes/dark.json`
- Modify: `web/themes/Graphite.json`
- Modify: `web/themes/Fog.json`
- Modify: `web/themes/Soft.json`
- Modify: `web/locales/en.json`
- Modify: `web/locales/zh-TW.json`

**Interfaces:**
- Produces frontend state: `polygonMode: boolean`, `polygonPoints: Array<{x, y}>`, `polygonHover: {x, y} | null`.
- Produces: `clearPolygonDraft(render = true)`, `undoPolygonVertex()`, `closePolygon()`, and `submitPolygon(points)`.
- Consumes: `POST /api/polygon` from Task 1.
- Preserves: existing `act('confirm')` and `act('save')` backend behavior after polygon closure.

- [ ] **Step 1: Write the failing UI contract test**

Create `tests/test_polygon_ui.py`:

```python
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_polygon_button_and_frontend_flow_are_wired() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert 'id="modePolygonBtn"' in html
    assert "setMode('polygon')" in html
    assert "let polygonMode = false" in js
    assert "let polygonPoints = []" in js
    assert "function undoPolygonVertex()" in js
    assert "async function closePolygon()" in js
    assert "async function submitPolygon(points)" in js
    assert "fetch('/api/polygon'" in js
    assert "polygonPoints.pop()" in js
    assert "e.key === 'Escape' && polygonPoints.length" in js


def test_polygon_copy_and_theme_tokens_exist_in_every_variant() -> None:
    en = json.loads((ROOT / "web" / "locales" / "en.json").read_text(encoding="utf-8"))
    zh = json.loads((ROOT / "web" / "locales" / "zh-TW.json").read_text(encoding="utf-8"))
    for messages in (en, zh):
        assert messages["mode.polygon"]
        assert messages["tooltip.mode_polygon"]
        assert messages["polygon.hint"]
        assert messages["polygon.invalid"]
        assert messages["polygon.finish_first"]

    tokens = {
        "--mode-active-polygon-bg",
        "--mode-active-polygon-text",
        "--canvas-polygon-stroke",
        "--canvas-polygon-fill",
        "--canvas-polygon-vertex-fill",
        "--canvas-polygon-vertex-line",
    }
    for theme_path in (ROOT / "web" / "themes").glob("*.json"):
        theme = json.loads(theme_path.read_text(encoding="utf-8"))
        assert tokens <= theme.keys(), theme_path.name
```

- [ ] **Step 2: Run the UI test and verify it fails**

Run:

```powershell
pytest -q tests/test_polygon_ui.py
```

Expected: FAIL because the Polygon button, JavaScript state/functions, locales, and theme tokens are absent.

- [ ] **Step 3: Add the Polygon button, translations, and theme tokens**

Add the button between Box and Brush:

```html
<button id="modePolygonBtn" class="modeBtn" onclick="setMode('polygon')" title="Polygon mode">Polygon</button>
```

Add and wire these locale keys:

```json
"mode.polygon": "Polygon",
"tooltip.mode_polygon": "Polygon mode: click vertices, click the first point or double-click to close",
"polygon.hint": "Polygon · Click vertices · First point/double-click to close · Esc to cancel",
"polygon.invalid": "Polygon needs at least three non-collinear points.",
"polygon.finish_first": "Close or cancel the unfinished polygon first."
```

```json
"mode.polygon": "多邊形",
"tooltip.mode_polygon": "多邊形模式：逐點點選，點第一點或雙擊即可閉合",
"polygon.hint": "多邊形・點選頂點・點第一點／雙擊閉合・Esc 取消",
"polygon.invalid": "多邊形至少需要三個不共線的點。",
"polygon.finish_first": "請先閉合或取消尚未完成的多邊形。"
```

In `applyI18n()`, set `modePolygonBtn.textContent` and its title. Add the following defaults to
`:root` in `web/styles.css`:

```css
--mode-active-polygon-bg:#3a2518;
--mode-active-polygon-text:#ffad66;
--canvas-polygon-stroke:#ff8a4c;
--canvas-polygon-fill:rgba(255,80,40,0.16);
--canvas-polygon-vertex-fill:#fff4e8;
--canvas-polygon-vertex-line:#ff6f3c;
```

Mirror every token in every theme JSON with these exact values:

| Theme | Active background/text | Stroke/fill | Vertex fill/line |
|---|---|---|---|
| dark | `#3a2518` / `#ffad66` | `#ff8a4c` / `rgba(255,80,40,0.16)` | `#fff4e8` / `#ff6f3c` |
| Graphite | `#3b2d22` / `#ffb578` | `#ff9b63` / `rgba(255,110,55,0.16)` | `#fff4e8` / `#f47d42` |
| Fog | `#f5dfcf` / `#9c4f1f` | `#d96b32` / `rgba(217,107,50,0.14)` | `#ffffff` / `#bd5727` |
| Soft | `#ddc4b1` / `#774331` | `#b86645` / `rgba(184,102,69,0.15)` | `#fdf8f2` / `#9f5438` |

Style the active button without changing Point, Box, or Brush:

```css
.modeSeg .modeBtn.active.pg {
  background:var(--mode-active-polygon-bg);
  color:var(--mode-active-polygon-text);
}
```

- [ ] **Step 4: Add Polygon state and mode transitions**

Add DOM/state declarations:

```javascript
const modePolygonBtn = document.getElementById('modePolygonBtn');
let polygonMode = false;
let polygonPoints = [];
let polygonHover = null;
const POLYGON_CLOSE_RADIUS_PX = 10;
```

Extend `updateModeButtons()` and `setMode()` so exactly one mode is active. Leaving Polygon cancels only an unfinished local draft; Point remains the startup mode:

```javascript
function clearPolygonDraft(render = true) {
  polygonPoints = [];
  polygonHover = null;
  if (render) renderCanvas();
}

function updateModeButtons() {
  const mode = polygonMode ? 'polygon' : (boxMode ? 'box' : (editMode ? 'brush' : 'point'));
  for (const [button, name, styleClass] of [
    [modePointBtn, 'point', 'pb'],
    [modeBoxBtn, 'box', 'pb'],
    [modePolygonBtn, 'polygon', 'pg'],
    [modeBrushBtn, 'brush', 'br'],
  ]) {
    button.classList.toggle('active', mode === name);
    button.classList.toggle(styleClass, mode === name);
  }
}

function setMode(mode) {
  if (polygonMode && mode !== 'polygon' && polygonPoints.length) clearPolygonDraft(false);
  polygonMode = mode === 'polygon';
  boxMode = mode === 'box';
  editMode = mode === 'brush';
  dragBox = false;
  dragBrush = false;
  updateModeButtons();
  updateBrushButtons();
  renderCanvas();
}
```

- [ ] **Step 5: Render open polygons locally at constant screen size**

Add a `renderPolygonDraft()` helper and call it from `renderCanvas()` after the backend frame and Box overlay are drawn:

```javascript
function renderPolygonDraft() {
  if (!polygonMode || polygonPoints.length === 0) return;
  const scale = Math.max(0.01, viewScale);
  ctx.save();
  ctx.setTransform(viewScale, 0, 0, viewScale, viewTx, viewTy);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.lineWidth = 1.7 / scale;
  ctx.strokeStyle = themeColor('--canvas-polygon-stroke');
  ctx.fillStyle = themeColor('--canvas-polygon-fill');
  ctx.beginPath();
  ctx.moveTo(polygonPoints[0].x, polygonPoints[0].y);
  for (const point of polygonPoints.slice(1)) ctx.lineTo(point.x, point.y);
  if (polygonHover) ctx.lineTo(polygonHover.x, polygonHover.y);
  if (polygonPoints.length >= 3) ctx.fill();
  ctx.stroke();

  for (const [index, point] of polygonPoints.entries()) {
    ctx.beginPath();
    ctx.arc(point.x, point.y, (index === 0 ? 4.2 : 3.2) / scale, 0, Math.PI * 2);
    ctx.fillStyle = themeColor('--canvas-polygon-vertex-fill');
    ctx.fill();
    ctx.lineWidth = 1.4 / scale;
    ctx.strokeStyle = themeColor('--canvas-polygon-vertex-line');
    ctx.stroke();
  }
  ctx.restore();
}
```

Render the localized hint as a compact Canvas pill only while Polygon mode is active. Keep it in
screen coordinates so zoom does not change its size:

```javascript
function renderPolygonHint() {
  if (!polygonMode || !state || !state.ready) return;
  const label = t('polygon.hint');
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.font = '600 12px "Segoe UI", Arial, sans-serif';
  const width = Math.ceil(ctx.measureText(label).width) + 20;
  const height = 28;
  const x = Math.max(8, Math.round((cv.width - width) / 2));
  const y = 10;
  ctx.beginPath();
  ctx.roundRect(x, y, width, height, 8);
  ctx.fillStyle = themeColor('--ui-chip-bg');
  ctx.fill();
  ctx.strokeStyle = themeColor('--ui-line');
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = themeColor('--ui-chip-text');
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x + width / 2, y + height / 2);
  ctx.restore();
}
```

Call `renderPolygonDraft()` and then `renderPolygonHint()` near the end of `renderCanvas()`.

- [ ] **Step 6: Add local undo/cancel and safe action interception**

Add:

```javascript
function undoPolygonVertex() {
  if (!polygonMode || polygonPoints.length === 0) return false;
  polygonPoints.pop();
  if (polygonPoints.length === 0) polygonHover = null;
  renderCanvas();
  return true;
}
```

At the start of `act(action)`, intercept unfinished drafts:

```javascript
if (action === 'undo' && undoPolygonVertex()) return;
if (action === 'reset' && polygonPoints.length) {
  clearPolygonDraft();
  return;
}
if ((action === 'confirm' || action === 'save') && polygonPoints.length) {
  setStatusMessage(t('polygon.finish_first'));
  return;
}
if (action === 'next' || action === 'prev') clearPolygonDraft(false);
```

Before the existing generic shortcut lookup, handle `Escape`:

```javascript
if (e.key === 'Escape' && polygonPoints.length) {
  e.preventDefault();
  clearPolygonDraft();
  return;
}
```

Clear the draft when `drawFrame()` detects an image change and before applying a new source. This prevents vertices from leaking across images. `U` and `Ctrl+Z` keep their existing backend behavior whenever there is no Polygon draft.

- [ ] **Step 7: Add close gestures and one-shot API submission**

Add:

```javascript
function isNearFirstPolygonVertex(point) {
  if (polygonPoints.length < 3) return false;
  const first = polygonPoints[0];
  return Math.hypot(point.x - first.x, point.y - first.y)
    <= POLYGON_CLOSE_RADIUS_PX / Math.max(0.01, viewScale);
}

async function submitPolygon(points) {
  const response = await fetch('/api/polygon', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({points}),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const message = response.status === 400
      ? t('polygon.invalid')
      : t('error.generic', {err: error.detail || t('state.unknown')});
    setStatusMessage(message);
    return false;
  }
  return true;
}

async function closePolygon() {
  if (polygonPoints.length < 3) {
    setStatusMessage(t('polygon.invalid'));
    return;
  }
  const points = polygonPoints.map(({x, y}) => ({x, y}));
  if (!await submitPolygon(points)) return;
  clearPolygonDraft(false);
  await drawFrame();
}
```

Handle Polygon before Brush, Box, and Point inside `mousedown`:

```javascript
if (polygonMode) {
  if (e.button !== 0) return;
  const point = canvasToImage(e);
  if ((e.detail >= 2 && polygonPoints.length >= 3) || isNearFirstPolygonVertex(point)) {
    await closePolygon();
  } else {
    polygonPoints.push(point);
    polygonHover = point;
    renderCanvas();
  }
  return;
}
```

In `mousemove`, update `polygonHover` and call `renderCanvas()` while Polygon mode has vertices. The second event of a double-click closes without appending a duplicate last point. Right-click remains suppressed by the existing context-menu handler.

- [ ] **Step 8: Run UI contracts and full automated checks**

Run:

```powershell
pytest -q tests/test_polygon_ui.py tests/test_polygon_mode.py
pytest -q
python -m compileall -q main.py interactive_web.py src
```

Expected: both Polygon test files pass, the full suite passes, and compileall exits 0.

- [ ] **Step 9: Review the Task 2 checkpoint**

Run:

```powershell
Select-String -Path web\app.js -Pattern "fetch\('/api/polygon'|fetch\('/api/click'"
```

Verify Polygon has exactly one backend submission function and individual vertex additions contain no `fetch`. Check every theme JSON parses and contains the six Polygon tokens through `tests/test_polygon_ui.py`.

---

### Task 3: Document and Smoke-Test the Complete Workflow

**Files:**
- Modify: `README.md:27-78`
- Modify: `README.zh-TW.md:27-78`
- Modify: `docs/controls.md:3-46`

**Interfaces:**
- Documents the completed Task 1/2 UI and preserves the distinction between `Enter` and `S`.
- Verifies the browser flow against actual FastAPI state, frame rendering, Brush refinement, and saving.

- [ ] **Step 1: Update English and Traditional Chinese usage docs**

Add Polygon to the feature bullets and workflow sections in both READMEs. Include these exact behaviors:

```markdown
### Polygon Mode

- Select **Polygon**, then left-click around the object to add vertices.
- Click the first vertex or double-click the last vertex to close the shape.
- `U` / `Ctrl+Z` removes the last open vertex; `Esc` cancels the open polygon.
- Closing creates a red current-mask preview. Press `Enter` to confirm without writing the final export bundle, or `S` to confirm when needed and save.
- Switch to Brush after closing if the polygon edge needs refinement.
```

Add the equivalent Traditional Chinese section:

```markdown
### 多邊形模式

- 選擇 **多邊形**，再沿著物件外圍用左鍵逐點建立頂點。
- 點擊第一個頂點，或在最後一個頂點雙擊，即可閉合。
- 開放狀態下用 `U`／`Ctrl+Z` 復原上一個頂點，`Esc` 取消整個多邊形。
- 閉合後只會產生紅色待確認遮罩；`Enter` 僅確認（仍可能執行自動儲存），`S` 會在需要時先確認再輸出完整標註檔。
- 閉合後可切換到筆刷進一步修邊。
```

Update `docs/controls.md` mouse, keyboard, UI actions, and Notes sections with the same close/undo/cancel behavior. Do not document a Polygon keyboard toggle because none is added.

- [ ] **Step 2: Run automated verification once more**

Run:

```powershell
python -m compileall -q main.py interactive_web.py src
pytest -q
```

Expected: compileall exits 0 with no output and every test passes.

- [ ] **Step 3: Start a local server for manual browser verification**

Use the existing activated `SnapSeg-main` environment:

```powershell
python main.py
```

Open `http://127.0.0.1:7861`. Load one disposable test image/source without saving production annotations during interaction checks.

- [ ] **Step 4: Verify local drawing and cancellation**

Select Polygon and click at least four vertices. Confirm each click updates immediately without a SAM loading delay and without `/api/polygon` appearing in the server log. Verify zoom and pan keep lines and vertex markers visually small. Press `U`, then `Ctrl+Z`, and verify one vertex disappears per action. Press `Esc` and verify all open vertices disappear while confirmed instances remain unchanged.

- [ ] **Step 5: Verify closing, confirmation, save, and refinement**

Create one polygon and close it by clicking the first vertex. Verify one `/api/polygon` request occurs and a red current mask appears, but the Confirmed Instances count does not change. Press `Enter` and verify the count increases without writing the final export bundle; an autosave write is allowed. Create a second polygon, close by double-clicking, switch to Brush, refine one edge, and undo the Brush stroke; verify the polygon mask is restored. Press `S` and verify the second instance is confirmed and the normal output bundle is written.

- [ ] **Step 6: Verify safety across modes and images**

Start an unfinished polygon and attempt `Enter` and `S`; verify the localized finish/cancel warning appears and no instance is added or saved. Switch to Point/Box/Brush and verify the unfinished vertices disappear. Start another draft, navigate Next/Previous and Load Source, and verify vertices never carry into another image. Confirm Point, Box, Brush, Space overlay, instance numbering, and Delete still work.

- [ ] **Step 7: Stop the server and review changed files**

Stop with `Ctrl+C`. Run:

```powershell
Get-ChildItem tests\test_polygon_*.py, docs\superpowers\specs\2026-08-07-polygon-mode-design.md, docs\superpowers\plans\2026-08-07-polygon-mode.md | Select-Object FullName,Length
```

Confirm only source, tests, documentation, locales, and themes changed. If manual Save created disposable files under `outputs/`, report their exact paths to the user before removing or retaining them.
