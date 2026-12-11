# Real MuJoCo wrist-camera images

Captured on the aisle scene with `{"command": "inspect", "id": "<module>"}`:
640x480 JPEG, exactly what `check_bay` receives (the camera serves JPEG).

File name = `<module shown>_<light>.jpg`:

| File | Expect `check_bay(img, "<module shown>")` | Notes |
| --- | --- | --- |
| `R6-S1_fault.jpg` | match=True, light="fault" | row B |
| `R6-S2_ok.jpg` | match=False, light="ok" | row B; part of a second marker (R6-S1's top face) at the bottom edge |
| `R2-S2_ok.jpg` | match=False, light="ok" | row A; same extra marker at the bottom |

Mismatch case: `check_bay(R6-S2_ok.jpg, "R6-S1")` must be match=False (wrong label).
The light is a 20 mm cube just right of the label, a little lower than its center.
