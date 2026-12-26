"""Desktop app: drop clips in, check and change the shots the montage engine picks, render.

Runs entirely on this computer. Needs the ``app`` extra (PySide6): ``uv sync --extra app``.
"""

from __future__ import annotations

import importlib.util
import multiprocessing
import sys

CHECK_ARG = "--start-check"  # open the window, close it again: exit code 0 when it opened


def main(combined: bool = False) -> int:
    # In the standalone build, analysis worker processes start this same program;
    # freeze_support() runs the worker there instead of a second window.
    multiprocessing.freeze_support()
    from fpvedit.app import ownexe

    if ownexe.hop("okFPV" if combined else "FPVEdit", sys.argv[1:]):
        return 0  # started as pythonw.exe: carries on under the app's own name
    ownexe.keep_workers()
    if importlib.util.find_spec("PySide6") is None:
        message = (
            "The desktop app needs PySide6. Install it with "
            "`uv sync --extra app` or `pip install fpvedit[app]`."
        )
        print(message, file=sys.stderr)
        return 1
    if CHECK_ARG in sys.argv[1:]:
        from fpvedit.app.startcheck import start_check

        return start_check(combined)
    from fpvedit.app.window import FPVEDIT, OKFPV, run

    return run(sys.argv, OKFPV if combined else FPVEDIT)


def okfpv() -> int:
    """The combined app: the same window with the FlowFlight, FPVEdit and AnaHD modules."""
    return main(combined=True)
