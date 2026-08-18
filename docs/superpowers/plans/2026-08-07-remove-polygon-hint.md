# Remove Polygon Canvas Hint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the white Polygon instruction pill from the image canvas without changing Polygon controls or annotation behavior.

**Architecture:** Delete the isolated Canvas overlay renderer and its single call from the main canvas render pass. Protect the behavior with a source-contract test that fails while either the renderer or call remains.

**Tech Stack:** JavaScript Canvas UI, Python pytest source-contract tests

## Global Constraints

- Keep Polygon mode, the `G`, `U`, and `Esc` shortcuts, the first-vertex close target, and all annotation behavior unchanged.
- Keep the Polygon button tooltip, shortcut panel, documentation, and locale strings unchanged.
- This directory is not a Git repository, so no commit step is applicable.

---

### Task 1: Remove the Polygon Canvas Hint

**Files:**
- Modify: `tests/test_polygon_ui.py`
- Modify: `web/app.js:839-862,929`

**Interfaces:**
- Consumes: the existing `renderCanvas()` rendering flow in `web/app.js`
- Produces: a Polygon canvas without the `renderPolygonHint()` overlay; all other Polygon functions retain their existing signatures

- [ ] **Step 1: Write the failing source-contract test**

Append this test to `tests/test_polygon_ui.py`:

```python
def test_polygon_canvas_hint_is_not_rendered() -> None:
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert "function renderPolygonHint(" not in js
    assert "renderPolygonHint();" not in js
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m pytest tests\test_polygon_ui.py::test_polygon_canvas_hint_is_not_rendered -q
```

Expected: FAIL because `web/app.js` still contains `function renderPolygonHint()` and `renderPolygonHint();`.

- [ ] **Step 3: Remove the overlay renderer and call**

Delete the complete `renderPolygonHint()` function at `web/app.js:839-862`, from its declaration through its closing brace.

Also delete this call at the end of `renderCanvas()`:

```javascript
renderPolygonHint();
```

Do not change `renderPolygonDraft()`, Polygon keyboard handling, locale files, documentation, or button tooltips.

- [ ] **Step 4: Verify the focused test and syntax are GREEN**

Run:

```powershell
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m pytest tests\test_polygon_ui.py -q
node --check web\app.js
```

Expected: all Polygon UI tests pass and `node --check` exits with code 0.

- [ ] **Step 5: Run the full test suite**

Run:

```powershell
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m pytest -q
```

Expected: all tests pass with zero failures.

- [ ] **Step 6: Verify in the live interface**

Restart `python main.py`, reload `http://127.0.0.1:7861/`, enter Polygon mode, and confirm the white instruction pill is absent while the first-vertex close target still appears after the first click. Do not Confirm or Save test annotations.
