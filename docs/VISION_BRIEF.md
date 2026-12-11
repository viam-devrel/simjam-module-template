# Vision task brief — Sim Jam "server aisle" entry

Deadline 4:30 PM ET. Vision PR into main by 2:45.

## Context

Repo: github.com/JC989/arm-simjam-module (Viam module, Python, built with PyInstaller `--onefile`).
A UR5e on a floor rail drives down a server aisle to the rack/shelf named in a ticket.
Its wrist camera looks at that module; the robot pulls the module ONLY if vision confirms
it is the right one AND its status light shows a fault. The mechanics teammate owns
`simjam_test.py`; the vision teammate owns vision.

## Branch and files (touch only these — avoids merge conflicts)

Branch: `vision/check-bay` (from main). Run `git pull --rebase origin main` before every push.

- `src/models/rack_vision.py` — implement `check_bay` (stub already there; keep the signature)
- `scripts/make_labels.py` — generates the label images
- `assets/labels/*.png` — generated labels (commit them; **push to main by ~1:50**)
- `tests/test_rack_vision.py` — pytest
- `tests/images/` — test images (mechanics adds real sim snapshots ~2:00)
- `requirements.txt` — add: `opencv-python-headless>=4.8`, `numpy`, `Pillow`
- `docs/vision.md` — one paragraph, "how vision verifies the module", for the README

Do NOT edit `simjam_test.py`, `meta.json`, `machine-configs/`, or hot-reload the Arm-Sim-Jam machine.

## The contract (`src/models/rack_vision.py` — do not change without telling the mechanics teammate)

```python
@dataclass
class BayCheck:
    match: bool            # seen label == expected_id AND light == "fault"
    seen_id: str | None    # e.g. "R6-S2"
    light: str | None      # "fault" | "ok" | None
    detail: str            # short human reason, shown in the run summary on failure

def check_bay(image: PIL.Image.Image, expected_id: str) -> BayCheck
```

- Pure function of one RGB image. Never raise: on any problem return `match=False` and say why.
- Mechanics calls it with `camera.get_image()` → `viam.media.utils.pil.viam_to_pil_image(...)`.

## Labels (decided)

- ArUco, dictionary `cv2.aruco.DICT_4X4_50`. Use the OpenCV ≥ 4.7 API (`cv2.aruco.ArucoDetector`);
  aruco is in `opencv-python-headless`, no contrib needed.
- Module IDs: racks R1..R8, shelves S1..S3 → id string `"R{rack}-S{shelf}"`.
  Marker id = `(rack-1)*3 + (shelf-1)` (0..23).
- Label image: 600×600 px PNG, white background, marker 400×400 centered (100 px white quiet
  zone all round — ArUco needs it). File: `assets/labels/R{rack}-S{shelf}.png` (24 files).
- In the sim the image is a prop `texture`: it appears on EVERY face of the module box,
  untinted. The module's front face is 60 × 60 mm (square, so no stretching).
- The config loads them by URL:
  `https://raw.githubusercontent.com/JC989/arm-simjam-module/main/assets/labels/R6-S2.png`,
  so they must be on main early. The sim caches URLs: if a PNG changes, tell the mechanics
  teammate (they add `?v=2` to the URLs).

## Status light (decided)

- A 20 mm cube just to the RIGHT of each module's front face, as seen from the aisle
  (about 15 mm gap, same height as the module center).
- Fault = amber, RGB (1.0, 0.55, 0.0). OK = green, RGB (0.1, 0.8, 0.1). Plain colour, no texture.
- Sim lighting and shadows shift brightness: classify by HSV hue, not exact RGB.
- Neighbouring modules and lights may also be in frame: use the light immediately to the
  right of the DECODED marker that matches `expected_id` (search about one marker-width to
  its right), not just any amber pixel in the image.

## Camera (what the images look like)

- RGB, 640×480, wrist camera on the arm, looking roughly head-on (±15°) at the module front
  from about 250–350 mm, so the marker is about 80–150 px wide. Sim rendering: sharp, no noise.
- Cases to handle: a different marker is centred (ticket mismatch), the right marker with a
  green light (not faulty), no marker found, several markers in view.

## Tests

- Until real snapshots exist: synthesize images (paste a label and a coloured square onto a
  grey background, apply a mild perspective warp and scale) and test every case above.
- Real snapshots arrive in `tests/images/` named `<shown-id>_<light>.png`, e.g. `R6-S2_fault.png`,
  `R5-S2_ok.png`. The test derives the expected result from the filename and checks
  `check_bay(img, "R6-S2")` for each.
- Target: `check_bay` under 100 ms per image.

## Build check (before the 2:45 PR — OpenCV + PyInstaller is the main risk)

```sh
./setup.sh && ./build.sh && ls -lh dist/main
```

It must build without errors. If PyInstaller misses cv2, add `--collect-all cv2` to `build.sh`,
but tell the mechanics teammate first (`build.sh` is shared).

## Secrets

Never commit API keys or key IDs. If a script grabs live images, read credentials from
environment variables.

## Milestones

| Time | Milestone |
| --- | --- |
| 1:50 | labels on main |
| ~2:00 | real snapshots arrive in `tests/images/` (from mechanics) |
| 2:15 | `check_bay` passes synthetic tests |
| 2:45 | PR into main: tests passing, local build OK |
| 3:20 | `docs/vision.md` done |
