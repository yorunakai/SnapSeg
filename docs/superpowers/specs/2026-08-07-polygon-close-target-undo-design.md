# Polygon Close Target and Pre-Confirm Undo Design

## Goal

Make Polygon closure easier to understand and allow a completed but unconfirmed Polygon to be
discarded with `U`, while preserving the current vertex undo, Brush undo, Confirm, and confirmed
instance behavior.

## First-Vertex Close Target

- Keep all Polygon drawing inside the existing `renderPolygonDraft()` canvas renderer.
- Render ordinary vertices with the current small dot style.
- Render the first vertex as a compact double-ring target at a constant screen-space size:
  - a small filled center dot;
  - a thin inner outline;
  - a slightly larger outer outline that communicates "return here to close".
- Show the target as soon as the first vertex exists, including before the Polygon has three
  vertices.
- Once the Polygon has at least three vertices, highlight the outer ring when the pointer is within
  the existing `POLYGON_CLOSE_RADIUS_PX` hit area.
- Keep the marker small and do not add text, animation, numbering, or a large opaque background.
- Reuse the existing Polygon vertex and stroke theme tokens so every current theme remains valid.
- Keep the current click-first-point and double-click-last-point closure mechanisms unchanged.

## `U` State Behavior

The existing `U` shortcut continues to dispatch the generic `undo` action. Its behavior is defined
by the active editing state:

1. Open Polygon draft: remove only the last open vertex in the browser. If that was the last
   vertex, clear the local hover state. No server request is sent.
2. Brush edits on a closed Polygon: undo one Brush stroke at a time using the existing Brush undo
   stack. When the stack is exhausted, the mask returns to its Polygon base.
3. Closed, unconfirmed Polygon mask: clear the entire pending mask and all current-mask editing
   metadata. Do not remove any previously confirmed instance.
4. Confirmed instance: `U` does not delete it. The existing `Backspace` shortcut remains the only
   keyboard action for undoing the last confirmed instance.

The server handles item 3 in the existing `do_action("undo")` branch when
`current_mask_source == "polygon"`. It clears `current_mask`, `sam_mask`,
`current_mask_source`, `current_brush_radius`, last Brush coordinates, Brush base state, Brush undo
stack, and current preview score/latency. This mirrors cancellation of other pending prompts
without changing saved output files.

## Data and Persistence

- Closing a Polygon still creates only a pending current mask.
- Cancelling with `U` before Confirm creates no instance and writes no final COCO, YOLO, or mask
  output.
- Previously confirmed instances remain unchanged.
- Normal autosave behavior for already confirmed instances remains unchanged.
- No API route, output schema, model inference, class selection, or Polygon rasterization changes.

## Testing

- Frontend contract test verifies the first vertex has separate double-ring drawing and closable
  hover highlighting while ordinary vertices keep their current style.
- Existing frontend test continues to verify open-draft `U` removes one vertex locally.
- Backend test creates a Polygon, calls `do_action("undo")`, and verifies the current mask/source and
  editing metadata are cleared without adding or removing confirmed instances.
- Brush regression test verifies one `U` after a Brush stroke returns to the Polygon base and the
  next `U` clears that Polygon.
- Confirm regression test verifies a confirmed Polygon instance is not removed by `U`.
- Run JavaScript syntax checking, Python compilation, the complete pytest suite, and a real-browser
  interaction check before completion.

## Out of Scope

- Changing Polygon geometry or the closure hit radius.
- Adding a new Cancel button or a new shortcut.
- Making `U` remove confirmed instances.
- Changing `Esc`, `R`, `Enter`, `S`, or `Backspace` behavior.
- Adding animated markers or new theme tokens.
