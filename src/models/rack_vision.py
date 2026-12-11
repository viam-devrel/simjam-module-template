"""Vision check for the server-aisle task. OWNER: vision teammate.

The mechanics side (simjam_test.py) calls `check_bay` once the arm's wrist
camera is in front of the module the ticket names, and pulls the module only
if `match` is True. Keep this a plain function of an image so it can be
developed and tested on saved images (tests/images/) without a machine.

Contract (agree before changing it):
  - `expected_id` is the ticket's module, "<rack>-S<shelf>", e.g. "R6-S2".
  - `match` is True only if the label seen is `expected_id` AND its status
    light shows a fault. Anything else (wrong label, light ok, nothing
    found) is False, with the reason in `detail`.
  - Never raise for a bad image: return match=False and say why.

This stub approves everything so the mechanics can be built first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # Pillow/OpenCV go in requirements.txt when the real check lands
    from PIL import Image


@dataclass
class BayCheck:
    match: bool  # the module seen is the one the ticket names, and its light shows a fault
    seen_id: Optional[str]  # decoded label, e.g. "R6-S2"; None if no label was found
    light: Optional[str]  # "fault" | "ok" | None if no light was found
    detail: str  # short reason, shown in the run summary when the check fails


def check_bay(image: Image.Image, expected_id: str) -> BayCheck:
    """Look at one wrist-camera image and say whether it shows `expected_id` with a fault light."""
    # TODO(vision): decode the module label and read the status light.
    return BayCheck(match=True, seen_id=expected_id, light="fault", detail="stub: vision not implemented yet")
