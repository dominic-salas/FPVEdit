"""The measurement cache survives code edits, so measuring-code edits must be decided."""

from __future__ import annotations

import hashlib
from pathlib import Path

import fpvedit
from fpvedit.analysis import MEASUREMENT_MODULES, MEASUREMENT_VERSION

# The measuring code that MEASUREMENT_VERSION describes (line endings normalised). Version 1
# kept its number when recordings above 1080p got a faster decode (no loop filter, GPU
# scaling): their measurements move by under 1 %, and recordings up to 1080p are unchanged.
# It kept it again when large indexed recordings (4K MP4) took their layout samples by
# seeking: only those recordings can sample other frames; MPEG-TS and up to 1080p are as before.
# And again when a frame rate read as a whole multiple of the average (HDZero 90 fps files
# that say 180) took the average: those recordings were refused before, so none is cached.
PINNED = {1: "c45e9b05db2589abb4113b0b0e2405ef2c8929a47fc52d59cb8ad07132024e93"}


def test_measuring_code_matches_its_measurement_version() -> None:
    package = Path(fpvedit.__file__).parent
    digest = hashlib.sha256()
    for name in MEASUREMENT_MODULES:
        digest.update((package / name).read_bytes().replace(b"\r\n", b"\n"))
    assert PINNED.get(MEASUREMENT_VERSION) == digest.hexdigest(), (
        "The measuring code changed. If cached measurements would now differ, bump "
        "analysis.MEASUREMENT_VERSION; either way, pin this hash for the version: "
        + digest.hexdigest()
    )
