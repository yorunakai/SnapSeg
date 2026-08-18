# Polygon Annotation Mode Design

## Goal

Add a native polygon tool to SnapSeg for defects that are difficult to outline with SAM point or
box prompts. A polygon produces the same current-mask preview used by the existing workflow, so
Confirm, class assignment, autosave, and all exporters continue to work without LabelMe.

## Chosen interaction

- Add **Polygon** beside Point, Box, and Brush. Keep Point as the initial mode.
- Left-click adds polygon vertices in image coordinates.
- Draw a thin outline between vertices and a preview segment from the last vertex to the pointer.
- Close the polygon by clicking its first vertex or double-clicking the last vertex.
- Require at least three distinct vertices. An incomplete polygon cannot be confirmed.
- Closing fills the polygon as the existing red, semi-transparent current-mask preview. It does not
  create a confirmed instance automatically.
- After closing, the existing workflow remains unchanged: `Enter` confirms without writing the
  final export bundle (normal autosave may run), while `S` confirms the current mask when necessary
  and saves the annotation outputs.
- A closed polygon may be refined with Brush before confirmation.

## Editing and cancellation

- While drawing, `U` and `Ctrl+Z` remove the most recently added vertex.
- While drawing, `Esc` cancels the entire unfinished polygon without changing confirmed instances.
- Reset Prompt clears an unfinished polygon or a closed, unconfirmed polygon mask.
- Switching to another drawing mode cancels an unfinished polygon. A closed current mask remains
  available for Brush refinement or confirmation, matching existing current-mask behavior.
- Loading another image clears all transient polygon vertices.

## Architecture

### Frontend

`web/app.js` owns transient polygon UI state: active mode, image-space vertices, pointer position,
and whether the polygon is still open. The canvas draws the temporary vertices and edges locally,
so adding points does not make server requests and remains responsive.

When the polygon closes, the frontend sends its image-space vertices to a new polygon API endpoint.
The normal frame/state refresh then displays the server-generated current mask. The Polygon button,
short help text, and any error messages use locale entries and existing theme tokens.

### Backend

The endpoint validates the point list, acquires `session.lock`, and delegates mutation to an
`AnnotatorSession` polygon method. That method clamps vertices to image bounds, rasterizes them with
`cv2.fillPoly`, and assigns the result to `current_mask` with polygon as its source. It does not call
SAM and does not add an instance.

Confirm consumes `current_mask` through the existing code path. Consequently, instance numbering,
class selection, mask PNGs, COCO JSON, YOLO segmentation/bounding boxes, autosave, and dataset
packaging require no new export format.

## Errors and edge cases

- Reject fewer than three distinct vertices and zero-area polygons without altering the current
  mask.
- Clamp all coordinates before rasterization; ignore duplicate consecutive points.
- Disable Polygon interaction when no source image is loaded.
- If polygon creation fails, keep the open vertices visible and show a concise UI error so the user
  can adjust or cancel them.
- Existing confirmed masks are never changed by polygon cancellation or validation failure.

## Testing

- Backend tests cover valid rasterization, coordinate clamping, duplicate points, fewer than three
  vertices, and zero-area polygons.
- API tests verify validation and that session mutations occur under the existing endpoint pattern.
- Frontend behavior is checked for point placement, local undo, cancellation, both closing gestures,
  and clearing transient vertices on image/mode changes.
- Regression checks verify Point, Box, Brush, Confirm (`Enter`), confirm-and-save (`S`), autosave
  restore, and existing exporters.
- Run `python -m compileall -q main.py interactive_web.py src` and `pytest -q`.

## Out of scope

- Editing individual vertices after the polygon is closed.
- Holes, multiple disconnected regions in one polygon, Bézier curves, or polygon auto-confirm.
- Changing existing shortcuts or making Polygon the initial tool.
