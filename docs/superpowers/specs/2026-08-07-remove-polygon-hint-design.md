# Remove Polygon Canvas Hint Design

## Goal

Remove the white Polygon instruction pill rendered at the top of the image canvas.

## Scope

- Remove the `renderPolygonHint()` canvas-rendering function.
- Remove its call from `renderCanvas()`.
- Keep Polygon mode, the `G`, `U`, and `Esc` shortcuts, the first-vertex close target, and all annotation behavior unchanged.
- Keep the Polygon button tooltip, shortcut panel, documentation, and locale strings unchanged because they provide help outside the unwanted canvas overlay.

## Testing

- Add a frontend contract assertion that `renderPolygonHint` is absent from `web/app.js`.
- Run the focused Polygon UI tests.
- Run the full test suite and JavaScript syntax check.

## Success Criteria

- Entering Polygon mode no longer displays an instruction pill over the image.
- Polygon drawing and keyboard shortcuts behave exactly as before.
