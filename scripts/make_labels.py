#!/usr/bin/env python3
"""Generate the module label images: assets/labels/R{rack}-S{shelf}.png.

    pip install opencv-python-headless numpy
    python3 scripts/make_labels.py

Each label is an ArUco marker (dictionary DICT_4X4_50) with id
(rack - 1) * 3 + (shelf - 1), for racks R1..R8 and shelves S1..S3 (ids 0..23):
600 x 600 px, white background, the marker 400 x 400 in the middle. The
100 px white border is the quiet zone ArUco detection needs. PNG, not JPEG,
because JPEG blurs the marker's black/white edges.

The MuJoCo scene (scripts/make_rack.py) puts these on the modules as prop
textures, loaded from this repo's main branch on GitHub.
"""

from pathlib import Path

import cv2
import numpy as np

RACKS, SHELVES = 8, 3
SIZE, MARKER = 600, 400
OUT = Path(__file__).resolve().parent.parent / "assets" / "labels"


def marker_id(rack: int, shelf: int) -> int:
    return (rack - 1) * SHELVES + (shelf - 1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    for rack in range(1, RACKS + 1):
        for shelf in range(1, SHELVES + 1):
            mid = marker_id(rack, shelf)
            img = np.full((SIZE, SIZE), 255, np.uint8)
            off = (SIZE - MARKER) // 2
            img[off:off + MARKER, off:off + MARKER] = cv2.aruco.generateImageMarker(dictionary, mid, MARKER)
            # Round-trip check: the label must decode to its own id.
            _, ids, _ = detector.detectMarkers(img)
            assert ids is not None and ids.flatten().tolist() == [mid], (rack, shelf, ids)
            cv2.imwrite(str(OUT / f"R{rack}-S{shelf}.png"), img)
    print(f"wrote {RACKS * SHELVES} labels to {OUT}")


if __name__ == "__main__":
    main()
