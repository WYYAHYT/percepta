"""Percepta tool for the official SAM 3.1 Object Multiplex model."""

from __future__ import annotations

from .segmentation import SegmentationTool


class Sam31Tool(SegmentationTool):
    name = "sam3_1"
    runtime = "sam3-1"
    model = "SAM 3.1 Object Multiplex"
    adapter = "percepta.backends.sam3_1_adapter:Sam31Adapter"
    prompt_types = ("text", "box", "point")
