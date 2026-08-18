# Instance Number Labels Design

## Goal

Show a small number beside every confirmed mask so the image can be matched directly to the `#1`, `#2`, ... entries in **Confirmed Instances**.

## Chosen appearance

- Display only the number (`1`, `2`, `3`), without `#` or a leader line.
- Use a compact dark, semi-transparent rounded rectangle with a centered white digit.
- Keep the tag outside the mask with a small gap.
- Prefer positions inside the image and avoid covering another confirmed mask.
- Keep the displayed number equal to the instance's one-based position in the right-hand list.

## Visibility

- When annotation overlays are visible, confirmed masks and their number tags are visible together.
- When Space switches to the original-image view, masks and number tags are both hidden.
- The current unconfirmed red mask does not receive a number.

## Placement

For each confirmed mask, calculate its bounding box and try nearby candidate positions around its corners. Reject positions outside the image or overlapping any confirmed mask. Select the closest valid candidate. If no candidate is completely clear, select the in-bounds candidate with the smallest overlap.

## Implementation boundary

Draw the tags while the backend composes the annotated frame in `AnnotatorSession.render_frame()`. This keeps numbering synchronized with mask order and automatically uses the existing `show_annotations` flag controlled by Space. No annotation files, mask data, saved outputs, or class definitions change.

## Testing

- A placement test verifies that an available tag position does not cover mask pixels and remains in image bounds.
- A rendering test verifies that numbered pixels appear in annotated mode but not in original-image mode.
- Existing tests and Python syntax checks must continue to pass.
