"""Analysis without rendering: picture area, OSD layout, per-frame measurements, flight
state and the choice of what to keep.

`analyze` is what the CLI runs before rendering, and what tuning scripts run on their
own. Measuring every frame is the slow part, so the measurements can be cached: with a
cache directory, a second analysis of an unchanged recording with the same measurement
version and settings reads them back instead of decoding the video again. Flight-state
detection and selection always run, so their settings can be tuned against the cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import asdict, astuple, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fpvedit import __version__
from fpvedit.flight import FlightConfig, FlightState, detect_flight
from fpvedit.highlights import Selection, SelectionConfig, select_highlights
from fpvedit.lens import lens_of, recall, remember
from fpvedit.measure import (
    DecodeReport,
    GrayFrame,
    MeasureConfig,
    Measurements,
    analysis_frame_size,
    decode_frames,
    measure_frames,
    plan_layout,
)
from fpvedit.media import MediaInfo, Tools, output_rate
from fpvedit.motion import SPEED, Lens
from fpvedit.picture import (
    Area,
    PictureConfig,
    decoded_size,
    detect_active_area,
    sample_frames,
    sample_size,
    scale_area,
)
from fpvedit.source import (
    AUTO,
    PictureEvidence,
    Source,
    SourceConfig,
    active_aspect,
    classify,
    median_noise,
    parse_choice,
)

CACHE_FORMAT = 3
# Bump when a change to the measuring code (MEASUREMENT_MODULES) changes what it measures:
# cached measurements of other versions are then measured again. Other edits keep the
# cache, so app updates don't re-analyse every clip. tests/test_cache_key.py pins the
# measuring code, so editing it forces that decision.
MEASUREMENT_VERSION = 11
MEASUREMENT_MODULES = (
    *("analysis.py", "lens.py", "measure.py", "motion.py", "stretches.py", "travel.py"),
    *("picture.py", "media.py"),
)
LENS_SHARE = 0.1  # of the measuring time, for the progress shown
# Per-frame signals in the analysis JSON are summarised to this rate to keep it readable.
DOCUMENT_RATE = 10
_ARRAYS = ("brightness", "contrast", "noise", "change", "motion", "layout", "text", "thumbnails")


@dataclass(frozen=True)
class AnalysisConfig:
    picture: PictureConfig = field(default_factory=PictureConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)
    flight: FlightConfig = field(default_factory=FlightConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    # "auto" finds the kind of recording out; "analog", "hdzero" or "action" forces it. It
    # does not change the measurements, so it is not part of their cache key.
    source: str = AUTO
    source_rules: SourceConfig = field(default_factory=SourceConfig)


@dataclass(frozen=True)
class Analysis:
    info: MediaInfo
    area: Area
    overlay_fraction: float  # share of the analysed picture ignored as OSD/overlay
    measurements: Measurements
    flight: FlightState
    selection: Selection
    analysed_duration: float
    from_cache: bool
    warnings: tuple[str, ...]
    source: Source


def analyze(
    tools: Tools,
    info: MediaInfo,
    config: AnalysisConfig | None = None,
    *,
    cache_dir: Path | None = None,
    progress: Callable[[float], None] | None = None,
) -> Analysis:
    """Measure (or read from the cache), find the flight state and choose what to keep.

    ``progress`` is called with the share of the recording measured so far (0-1); if it
    raises, measuring stops and nothing is cached.
    """
    config = config or AnalysisConfig()
    cache_file = cache_path(cache_dir, tools, info, config) if cache_dir is not None else None
    cached = _read_cache(cache_file) if cache_file is not None else None
    if cached is not None and cache_dir is not None and cached[2].lens is None:
        # Measured before any recording had told this camera's lens: now one has.
        cached = cached if recall(cache_dir, info, cached[0]) is None else None
    notes: tuple[str, ...] = ()
    if cached is not None:
        area, overlay_fraction, measurements, warnings = cached
        from_cache = True
    else:
        area, overlay_fraction, measurements, warnings = _measure(
            tools, info, config, progress, cache_dir
        )
        from_cache = False
        if cache_file is not None:
            try:
                _write_cache(cache_file, area, overlay_fraction, measurements, warnings)
            except OSError as exc:
                notes = (f"could not write the measurement cache ({exc}); continuing without it",)

    source = find_source(info, area, measurements, config)
    flight = detect_flight(_as_seen_by(source, measurements), config.flight)
    selection = select_highlights(measurements, flight, config.selection)
    return Analysis(
        info=info,
        area=area,
        overlay_fraction=overlay_fraction,
        measurements=measurements,
        flight=flight,
        selection=selection,
        analysed_duration=len(measurements) / measurements.fps,
        from_cache=from_cache,
        warnings=(*warnings, *notes, *selection.warnings),
        source=source,
    )


def find_source(
    info: MediaInfo, area: Area, measurements: Measurements, config: AnalysisConfig
) -> Source:
    """The kind of recording: the user's choice, else found out from the file and picture."""
    forced = parse_choice(config.source)
    if forced is not None:
        return Source(forced, "chosen by the user", forced=True)
    full = decoded_size(info)
    evidence = PictureEvidence(
        active_aspect=active_aspect(info, area.width, area.height, full),
        bars_share=max(0.0, 1.0 - area.width * area.height / (full[0] * full[1])),
        noise=median_noise(measurements.noise),
        osd_found=bool(np.isfinite(measurements.layout).any()),
    )
    return classify(info, evidence, config.source_rules)


def _as_seen_by(source: Source, measurements: Measurements) -> Measurements:
    """The measurements an action camera's flight is judged by: without an OSD layout.

    Bright static detail in an action camera's picture is scenery or a prop guard, not an
    OSD, so no layout is taken as found and the rules for recordings without one apply.
    """
    if source.kind.has_osd:
        return measurements
    return replace(measurements, layout=np.full(len(measurements), np.nan))


def _measure(
    tools: Tools,
    info: MediaInfo,
    config: AnalysisConfig,
    progress: Callable[[float], None] | None = None,
    cache_dir: Path | None = None,
) -> tuple[Area, float, Measurements, tuple[str, ...]]:
    samples = sample_frames(tools, info, count=config.measure.layout_samples)
    shown = sample_size(info)  # the samples may be smaller than the recording
    sample_area = detect_active_area(samples, shown, config.picture)
    area = scale_area(sample_area, shown, decoded_size(info))
    size = analysis_frame_size(info, area, config.measure.height)
    layout = plan_layout(samples, sample_area, size, config.measure, config.picture)
    fps = float(output_rate(info))
    report = DecodeReport()
    # First how the lens draws, a small part of the work, then every frame through it.
    first, rest = (lambda _: None), progress
    if progress is not None:
        told = progress

        def first(share: float) -> None:
            told(LENS_SHARE * share)

        def rest(share: float) -> None:
            told(LENS_SHARE + (1.0 - LENS_SHARE) * share)

    lens = lens_of(tools, info, area, progress=first)
    if cache_dir is not None:
        if lens is None:
            lens = recall(cache_dir, info, area)
        else:
            remember(cache_dir, info, area, lens)
    with closing(decode_frames(tools, info, area, size, fps, report)) as decoded:
        frames: Iterator[GrayFrame] = decoded
        if rest is not None:
            frames = _reporting(decoded, round(fps * (info.duration or 0.0)), rest)
        measurements = measure_frames(
            frames, fps, layout, config.measure, lens, info.video.frame_rate
        )
    overlay_fraction = float(layout.overlay.mean()) if layout.overlay is not None else 0.0
    return area, overlay_fraction, measurements, tuple(report.warnings)


def _reporting(
    frames: Iterator[GrayFrame], expected: int, progress: Callable[[float], None]
) -> Iterator[GrayFrame]:
    """Pass ``frames`` through, reporting progress every 30 frames."""
    for index, frame in enumerate(frames):
        if index % 30 == 0:
            progress(min(1.0, index / expected) if expected > 0 else 0.0)
        yield frame


def cache_path(cache_dir: Path, tools: Tools, info: MediaInfo, config: AnalysisConfig) -> Path:
    """The cache file for this recording, measurement version, FFmpeg version and settings.

    A recording is known by its file name, size and modification time, so a clip copied
    or moved to another folder (times kept) still finds its measurements.
    """
    stat = info.path.stat()
    settings = {
        "format": CACHE_FORMAT,
        "ffmpeg_major": tools.ffmpeg_major,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "picture": asdict(config.picture),
        "measure": asdict(config.measure),
    }
    return _keyed(
        cache_dir, info, {**settings, "measurement": MEASUREMENT_VERSION, "name": info.path.name}
    )


def _keyed(cache_dir: Path, info: MediaInfo, key: dict[str, Any]) -> Path:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{info.path.stem}.{digest}.measurements.npz"


def _read_cache(path: Path) -> tuple[Area, float, Measurements, tuple[str, ...]] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta: dict[str, Any] = json.loads(str(data["meta"]))
            arrays = {name: data[name] for name in _ARRAYS}
        measurements = Measurements(
            fps=float(meta["fps"]),
            thumbnail_every=int(meta["thumbnail_every"]),
            lens=Lens(*(float(v) for v in meta["lens"])) if meta["lens"] else None,
            **arrays,
        )
        return (
            Area(*(int(v) for v in meta["area"])),
            float(meta["overlay_fraction"]),
            measurements,
            tuple(str(w) for w in meta["warnings"]),
        )
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error):
        return None  # damaged, truncated or from an older layout: measure again


def _write_cache(
    path: Path,
    area: Area,
    overlay_fraction: float,
    measurements: Measurements,
    warnings: tuple[str, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "fps": measurements.fps,
        "thumbnail_every": measurements.thumbnail_every,
        "area": [area.x, area.y, area.width, area.height],
        "overlay_fraction": overlay_fraction,
        "warnings": list(warnings),
        "lens": None if measurements.lens is None else list(astuple(measurements.lens)),
    }
    arrays = {name: getattr(measurements, name) for name in _ARRAYS}
    # A name of its own: another process may be writing the same measurements right now.
    handle, name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".partial.npz", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        np.savez_compressed(temporary, meta=np.array(json.dumps(meta)), **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _summary(values: NDArray[np.floating], step: int, how: str = "mean") -> list[float]:
    """Mean (or max) over every ``step`` frames, NaN as 0, rounded for the JSON file."""
    usable = len(values) // step * step
    if usable == 0:
        return []
    blocks = np.nan_to_num(np.asarray(values[:usable], dtype=np.float64)).reshape(-1, step)
    result = blocks.max(axis=1) if how == "max" else blocks.mean(axis=1)
    return [round(float(v), 4) for v in result]


def analysis_document(analysis: Analysis, tools: Tools, config: AnalysisConfig) -> dict[str, Any]:
    """JSON-ready description of an analysis (written by --keep-intermediates)."""
    m = analysis.measurements
    selection = analysis.selection
    area = analysis.area
    step = max(1, round(m.fps / DOCUMENT_RATE))
    rotation_rate = np.linalg.norm(np.nan_to_num(m.motion[:, :3]), axis=1)
    return {
        "fpvedit_version": __version__,
        "ffmpeg_major": tools.ffmpeg_major,
        "source": str(analysis.info.path),
        "config": asdict(config),
        "picture": {
            "active_area": [area.x, area.y, area.width, area.height],
            "overlay_fraction": round(analysis.overlay_fraction, 4),
        },
        "source_kind": {
            "kind": analysis.source.kind.value,
            "label": analysis.source.kind.label,
            "reason": analysis.source.reason,
            "chosen": analysis.source.forced,
        },
        "fps": m.fps,
        "flight": {
            "has_osd": analysis.flight.has_osd,
            "armed": [[round(a, 3), round(b, 3)] for a, b in analysis.flight.armed],
            "screens": [
                {"kind": e.kind.value, "start": round(e.start, 3), "end": round(e.end, 3)}
                for e in analysis.flight.events
            ],
        },
        "signals": {
            "rate_hz": m.fps / step,
            "rotation_deg_s_max": _summary(rotation_rate, step, "max"),
            "image_speed": _summary(m.motion[:, SPEED], step),
            "osd_layout": _summary(m.layout, step),
            "noise": _summary(m.noise, step),
            "brightness": _summary(m.brightness, step),
        },
        "selection": {
            "mode": selection.mode.value,
            "retention": selection.retention,
            "intervals": [[i.start, i.end] for i in selection.intervals],
            "cuts": [
                {"start": round(c.start, 3), "end": round(c.end, 3), "reason": c.reason.value}
                for c in selection.cuts
            ],
            "warnings": list(selection.warnings),
        },
    }
