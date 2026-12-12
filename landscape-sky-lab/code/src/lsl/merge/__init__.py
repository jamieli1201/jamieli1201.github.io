"""Module 2: Linear scene-referred computational merge engines."""

from lsl.merge.astro import stack_night_sky, stack_star_trails
from lsl.merge.focus_stack import focus_stack
from lsl.merge.hdr import merge_hdr
from lsl.merge.panorama import stitch_panorama
from lsl.merge.timelapse import process_timelapse

__all__ = [
    "focus_stack",
    "merge_hdr",
    "process_timelapse",
    "stack_night_sky",
    "stack_star_trails",
    "stitch_panorama",
]
