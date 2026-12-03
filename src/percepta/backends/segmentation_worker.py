"""Run the single-image segmentation protocol with model stdout sent to stderr."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

from .worker import main as segmentation_main


@contextmanager
def response_stream():
    """Keep the framing stream separate from Python and native model logging."""
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as wire:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        yield wire


if __name__ == "__main__":
    with response_stream() as stream:
        raise SystemExit(segmentation_main(stdout=stream))
