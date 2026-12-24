"""Turns what the engine reports into one plain sentence for the window.

The engine's own words (FFmpeg's output, paths, install commands) go to the log.
"""

from __future__ import annotations

import re

# (words in the engine's message, what the window says about the recording)
ABOUT_A_CLIP = (
    ("not a readable video file", "it cannot be read as a video"),
    ("has no video stream", "it has no picture"),
    ("input not found", "it is no longer there"),
    ("could not be analysed", "it could not be analysed"),
    (
        "variable frame rate",
        "its frame rate changes, so it was left out; convert it to a constant frame rate first",
    ),
    ("nothing usable", "no flying worth keeping was found"),
    ("decoder reported problems", "parts of it are damaged, so some shots may be missing"),
)
ABOUT_THE_APP = (
    (
        "gravity model is not installed",
        "Tricks are named from the picture's movement only, so some names may be wrong.",
    ),
    ("tricks' turns could not be measured", "The tricks' turns could not be measured this time."),
    ("image model is not installed", "The star ratings leave out how good the scenery looks."),
    ("image model could not run", "The star ratings leave out how good the scenery looks."),
)
NAME = re.compile(r"^([^\\/:\n]+?\.(?:ts|mp4|mov|mkv|avi|m4v))\b", re.IGNORECASE)
TECHNICAL = re.compile(r"exit code|uv sync|\n|[A-Za-z]:\\")


def reason(note: str) -> str | None:
    """What is wrong with a recording, without its name; None for any other note."""
    return next((said for words, said in ABOUT_A_CLIP if words in note), None)


def plain(note: str) -> str:
    """``note`` as one sentence without paths, commands or FFmpeg's output."""
    for words, said in ABOUT_THE_APP:
        if words in note:
            return said
    why = reason(note)
    if why is not None:
        name = NAME.match(note)
        return f"{name.group(1)}: {why}." if name else f"{why[0].upper()}{why[1:]}."
    if TECHNICAL.search(note):
        name = NAME.match(note)
        if name and note[name.end() :].startswith(":"):
            return f"{name.group(1)}: something did not work and the details are in the log."
        return "Something did not work and the details are in the log."
    return note


def failure(message: str) -> str:
    """Why a video was not made; what the pilot can put right is said, FFmpeg's other
    words are only in the log."""
    if "No space left on device" in message:
        return "The disk is full. Free some space, or save the video on another disk."
    if "Permission denied" in message:
        return (
            "Access to a file was refused. Close the video if it is open in another app, "
            "or save it in another folder."
        )
    if "exit code" in message:
        return "The video could not be made. Menu, Open the log folder has the details."
    return message
