# Polygon Close Target and Pre-Confirm Undo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show a compact double-ring closure target on the first Polygon vertex and make `U` discard a closed, unconfirmed Polygon without affecting confirmed instances.

**Architecture:** Keep open-draft vertex undo and all Polygon drawing in the existing browser code. Extend the server's generic `undo` state machine with one Polygon-current-mask branch, so Brush strokes still unwind before the base Polygon is discarded and no new API action is introduced.

**Tech Stack:** Python 3, NumPy, FastAPI session logic, vanilla JavaScript Canvas, pytest, Node.js syntax checking, Playwright browser verification.

## Global Constraints

- The first vertex uses a small static double-ring target with a hover highlight; do not add text, animation, numbering, a large background, or new theme tokens.
- Keep the existing first-point click and last-point double-click closure mechanisms and `POLYGON_CLOSE_RADIUS_PX` value unchanged.
- Open Polygon `U` removes one local vertex; closed unconfirmed Polygon `U` clears the entire pending Polygon.
- Brush edits undo one stroke at a time; after returning to the Polygon base, the next `U` clears the Polygon.
- `U` must not remove confirmed instances; `Backspace` remains the confirmed-instance undo shortcut.
- Do not change output schemas, model inference, class selection, Polygon rasterization, or `Esc`, `R`, `Enter`, `S`, and `Backspace` behavior.
- This workspace is not a Git repository, so commit steps are omitted.

---

## File Structure

- `tests/test_polygon_mode.py`: server-side undo state transitions and confirmed-instance regression tests.
- `interactive_web.py`: Polygon branch in the existing `do_action("undo")` state machine.
- `tests/test_polygon_ui.py`: Canvas close-target and documentation contract tests.
- `web/app.js`: ordinary-vertex and first-vertex close-target drawing functions.
- `README.md`, `README.zh-TW.md`, `docs/controls.md`: documented `U` behavior before Confirm.

### Task 1: Closed Polygon Undo State

**Files:**
- Modify: `tests/test_polygon_mode.py`
- Modify: `interactive_web.py:1367-1410`

**Interfaces:**
- Consumes: `AnnotatorSession.set_polygon(points)` and `AnnotatorSession.do_action("undo")`.
- Produces: an `undo` transition from `current_mask_source == "polygon"` to an empty pending-preview state.

- [ ] **Step 1: Write failing backend tests**

Add these tests after the existing Brush/Polygon regression test:

```python
def test_undo_cancels_closed_unconfirmed_polygon_after_brush_undo() -> None:
    session = make_session()
    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])
    polygon_mask = session.current_mask.copy()

    assert session.brush(5, 5, 2, erase=True)
    session._brush_stroke_active = False
    session.do_action("undo")
    assert session.current_mask_source == "polygon"
    assert np.array_equal(session.current_mask, polygon_mask)

    session.do_action("undo")
    assert session.current_mask is None
    assert session.sam_mask is None
    assert session.current_mask_source is None
    assert session.current_brush_radius is None
    assert session._last_brush_xy is None
    assert session._last_brush_erase is None
    assert session._brush_base_mask is None
    assert session._brush_base_source is None
    assert session._brush_undo_stack == []
    assert session._brush_stroke_active is False
    assert session.last_score == 0.0
    assert session.last_latency_ms == 0.0
    assert session.states[str(session.current_image)].instances == []


def test_undo_does_not_remove_confirmed_polygon_instance() -> None:
    session = make_session()
    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])
    assert session.confirm()
    assert len(session.states[str(session.current_image)].instances) == 1

    session.do_action("undo")

    assert len(session.states[str(session.current_image)].instances) == 1
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_mode.py::test_undo_cancels_closed_unconfirmed_polygon_after_brush_undo tests\test_polygon_mode.py::test_undo_does_not_remove_confirmed_polygon_instance
```

Expected: the cancellation test fails because the second `undo` currently leaves the Polygon mask in place; the confirmed-instance test passes as a regression guard.

- [ ] **Step 3: Add the Polygon undo branch**

Add this branch after the existing `current_box` undo branch:

```python
            elif self.current_mask_source == "polygon":
                self.current_mask = None
                self.sam_mask = None
                self.current_mask_source = None
                self.current_brush_radius = None
                self._last_brush_xy = None
                self._last_brush_erase = None
                self._brush_base_mask = None
                self._brush_base_source = None
                self._brush_undo_stack.clear()
                self._brush_stroke_active = False
                self.last_score = 0.0
                self.last_latency_ms = 0.0
```

- [ ] **Step 4: Run the focused backend tests and verify GREEN**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_mode.py
```

Expected: every Polygon backend test passes.

### Task 2: First-Vertex Double-Ring Target

**Files:**
- Modify: `tests/test_polygon_ui.py`
- Modify: `web/app.js:775-807`

**Interfaces:**
- Consumes: `polygonPoints`, `polygonHover`, `isNearFirstPolygonVertex(point)`, existing Polygon theme tokens, and Canvas `ctx`.
- Produces: `renderPolygonVertex(point, scale)` for ordinary vertices and `renderPolygonCloseTarget(point, scale, hovered)` for the first vertex.

- [ ] **Step 1: Write the failing frontend contract test**

Extend `test_polygon_button_and_frontend_flow_are_wired()` with:

```python
    assert "function renderPolygonVertex(point, scale)" in js
    assert "function renderPolygonCloseTarget(point, scale, hovered)" in js
    assert "for (const point of polygonPoints.slice(1)) renderPolygonVertex(point, scale);" in js
    assert "const closeTargetHovered = polygonPoints.length >= 3" in js
    assert "renderPolygonCloseTarget(polygonPoints[0], scale, closeTargetHovered);" in js
    assert "hovered ? 8.5 : 7.2" in js
```

- [ ] **Step 2: Run the focused frontend test and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py::test_polygon_button_and_frontend_flow_are_wired
```

Expected: FAIL because the two dedicated vertex renderers and close-target hover expression do not exist.

- [ ] **Step 3: Add ordinary and close-target renderers**

Add these functions before `renderPolygonDraft()`:

```javascript
function renderPolygonVertex(point, scale) {
  ctx.beginPath();
  ctx.arc(point.x, point.y, 3.2 / scale, 0, Math.PI * 2);
  ctx.fillStyle = themeColor('--canvas-polygon-vertex-fill');
  ctx.fill();
  ctx.lineWidth = 1.4 / scale;
  ctx.strokeStyle = themeColor('--canvas-polygon-vertex-line');
  ctx.stroke();
}

function renderPolygonCloseTarget(point, scale, hovered) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(point.x, point.y, (hovered ? 8.5 : 7.2) / scale, 0, Math.PI * 2);
  ctx.globalAlpha = hovered ? 1 : 0.78;
  ctx.lineWidth = (hovered ? 2.2 : 1.5) / scale;
  ctx.strokeStyle = themeColor('--canvas-polygon-stroke');
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(point.x, point.y, 4.2 / scale, 0, Math.PI * 2);
  ctx.globalAlpha = 1;
  ctx.fillStyle = themeColor('--canvas-polygon-vertex-fill');
  ctx.fill();
  ctx.lineWidth = 1.4 / scale;
  ctx.strokeStyle = themeColor('--canvas-polygon-vertex-line');
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(point.x, point.y, 1.5 / scale, 0, Math.PI * 2);
  ctx.fillStyle = themeColor('--canvas-polygon-stroke');
  ctx.fill();
  ctx.restore();
}
```

Replace the existing all-vertices loop in `renderPolygonDraft()` with:

```javascript
  for (const point of polygonPoints.slice(1)) renderPolygonVertex(point, scale);
  const closeTargetHovered = polygonPoints.length >= 3
    && polygonHover
    && isNearFirstPolygonVertex(polygonHover);
  renderPolygonCloseTarget(polygonPoints[0], scale, closeTargetHovered);
```

- [ ] **Step 4: Run the focused frontend test and JavaScript syntax check**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py::test_polygon_button_and_frontend_flow_are_wired
node --check web\app.js
```

Expected: the test passes and Node exits with code 0.

### Task 3: Document the Two-Stage `U` Behavior

**Files:**
- Modify: `tests/test_polygon_ui.py`
- Modify: `README.md:65-74`
- Modify: `README.zh-TW.md:65-74`
- Modify: `docs/controls.md:21-31, 51-60`

**Interfaces:**
- Consumes: the open-draft and closed-pending `U` behavior from Tasks 1-2.
- Produces: matching English and Traditional Chinese operating instructions.

- [ ] **Step 1: Write the failing documentation assertions**

Extend `test_polygon_shortcut_is_documented()` with:

```python
    assert "after closure, `U` discards the pending Polygon before confirmation" in readme
    assert "閉合後、確認前按 `U` 會取消整個待確認多邊形" in readme_zh
    assert "closed and unconfirmed: discard the entire pending Polygon" in controls
```

- [ ] **Step 2: Run the documentation test and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py::test_polygon_shortcut_is_documented
```

Expected: FAIL because the new closed-pending behavior is not documented.

- [ ] **Step 3: Update all three documents**

Use these exact instructions:

```markdown
- `U` / `Ctrl+Z` removes the last open vertex; after closure, `U` discards the pending Polygon before confirmation
```

```markdown
- 開放狀態下用 `U`／`Ctrl+Z` 復原上一個頂點；閉合後、確認前按 `U` 會取消整個待確認多邊形
```

```markdown
- `U` / `Ctrl+Z`: open Polygon: remove the last vertex; closed and unconfirmed: discard the entire pending Polygon
```

- [ ] **Step 4: Run the documentation test and verify GREEN**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_polygon_ui.py::test_polygon_shortcut_is_documented
```

Expected: `1 passed`.

### Task 4: Full Verification

**Files:**
- Verify only: all modified files.

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: evidence that Polygon, Brush, confirmed-instance undo, exporters, packaging, syntax, and UI behavior remain valid.

- [ ] **Step 1: Run syntax and compilation checks**

Run:

```powershell
node --check web\app.js
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m compileall -q interactive_web.py tests
```

Expected: both commands exit with code 0.

- [ ] **Step 2: Run the complete pytest suite**

Run outside the restricted sandbox because existing exporter tests create `tests/.tmp_tests`:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests
```

Expected: every test passes with no failures.

- [ ] **Step 3: Verify the first-point target in a fresh browser**

Load the current static frontend in a fresh Playwright browser session, enter Polygon mode, click
one point, and verify that the Canvas runs without JavaScript errors. Then create a three-point
draft and move within the first-point hit radius to verify the close target remains visible and
highlighted. Do not Confirm or Save any annotation.

- [ ] **Step 4: Self-review against the approved spec**

Verify that the only behavior changes are the first-vertex target and the closed-pending Polygon
undo branch, all existing shortcut assignments are unchanged, and no output or persistence code
was modified.
