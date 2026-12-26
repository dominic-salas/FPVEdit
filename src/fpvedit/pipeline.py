"""The editing pipeline: probe, analyse, pick the shots, rate them, render and validate.

A montage (`run_montage`) is made of the best shots of several recordings (`montage.py`);
a trim (`run_trim`) edits one recording as a whole flight (`highlights.py`). The command
line (`cli.py`) and the desktop app (`app/`) both run it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import multiprocessing
import os
import queue
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fpvedit import __version__, attitude, comeback, gyro, osd
from fpvedit.analysis import Analysis, AnalysisConfig, analysis_document, analyze, cache_path
from fpvedit.combo import Combo, ComboRun, score_combos
from fpvedit.errors import (
    CancelledError,
    FPVEditError,
    InvalidInputError,
    NoFlightContentError,
    OutputExistsError,
)
from fpvedit.flight import FlightConfig, runs
from fpvedit.highlights import RULES_SCALE, Interval, Selection, SelectionConfig
from fpvedit.learned import LearnedNames
from fpvedit.lines import Line, LinesConfig, find_lines, no_lines_message, pick_lines
from fpvedit.measure import MeasureConfig, Measurements
from fpvedit.media import (
    AudioFile,
    MediaInfo,
    Tools,
    find_tools,
    frame_gaps,
    frame_times,
    is_variable_rate,
    output_rate,
    probe,
    probe_audio,
)
from fpvedit.montage import (
    CutMap,
    Moment,
    MomentKind,
    MontageConfig,
    Shot,
    candidate_shots,
    cut_map,
    find_moments,
    pick_shots,
)
from fpvedit.motion import READS
from fpvedit.overlay import (
    OverlayConfig,
    ass_filter,
    ass_for_parts,
    ass_for_segments,
    canvas_for,
    filled,
)
from fpvedit.pairing import Pair, Recording, pair_recordings, turning
from fpvedit.picture import (
    PictureConfig,
    decoded_size,
    detect_active_area,
    osd_items,
    sample_frames,
    sample_size,
    scale_area,
)
from fpvedit.rating import ClipSignals, rate_shot
from fpvedit.render import (
    EncodeConfig,
    Fit,
    add_music,
    encoders,
    expected_frame_count,
    finalize_output,
    join_parts,
    render,
    resolve_output_path,
    snap_to_frames,
    temporary_output,
    validate_output,
    with_fallback,
    without_gaps,
)
from fpvedit.source import AUTO, Source, SourceKind
from fpvedit.streak import cue_times, mix_cues
from fpvedit.taste import RatedShot, Ratings, Taste
from fpvedit.trickreader.cameras import View, tilt_of, together
from fpvedit.trickreader.strokes import strokes
from fpvedit.trickreader.track import FLOW_READS, GravityReading, Track, off_the_ground
from fpvedit.tricks import (
    PATTERNS,
    SPIN_PARTS,
    TrickConfig,
    name_measured,
    spin_name,
    trippy_frames,
)

DEFAULT_MIN_STARS = 3  # shots rated below this are left out of a montage (can be added)


@dataclass(frozen=True)
class PipelineConfig:
    picture: PictureConfig = field(default_factory=PictureConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)
    flight: FlightConfig = field(default_factory=FlightConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    montage: MontageConfig = field(default_factory=MontageConfig)
    lines: LinesConfig = field(default_factory=LinesConfig)
    encode: EncodeConfig = field(default_factory=EncodeConfig)
    source: str = AUTO  # "auto", or the kind of recording to assume: analog, hdzero, action

    @property
    def analysis(self) -> AnalysisConfig:
        return AnalysisConfig(
            picture=self.picture,
            measure=self.measure,
            flight=self.flight,
            selection=self.selection,
            source=self.source,
        )


@dataclass(frozen=True)
class Result:
    output: Path  # the video, or the analysis file with analyze_only
    analysis_file: Path | None
    from_cache: bool  # measurements were read from --cache-dir instead of decoded
    original_duration: float
    edited_duration: float
    elapsed: float
    selection: Selection
    warnings: tuple[str, ...]
    encoder: str | None = None  # the video codec used; None when no video was written
    source: Source | None = None  # the kind of recording that was edited


MONTAGE_SUFFIX = "_montage"
LINES_SUFFIX = "_lines"


@dataclass(frozen=True)
class Clip:
    """One input of a montage that has usable footage.

    Only what rendering needs is kept: the per-frame measurements of each clip are
    dropped once its candidate shots are found, so memory does not grow with the number
    of clips. ``cuts`` keeps the little a shot built by hand needs (about 2.6 MB per ten
    minutes at 60 fps).
    """

    index: int
    info: MediaInfo
    times: NDArray[np.float64] | None
    analysed_duration: float
    cuts: CutMap | None = field(default=None, compare=False, repr=False)
    lines: tuple[Line, ...] = ()  # the longest-lines mode's lines of this recording
    source: Source | None = None  # what kind of recording it is


@dataclass(frozen=True)
class MontageResult:
    output: Path  # the video, or the plan file with analyze_only
    plan_file: Path | None
    clips: tuple[Path, ...]
    shots: tuple[Shot, ...]
    footage_duration: float  # all clips together
    edited_duration: float
    elapsed: float
    warnings: tuple[str, ...]
    encoder: str | None = None  # the video codec used; None when no video was written
    lines: tuple[Line, ...] = ()  # with `run_lines`: the lines, which are the shots
    sources: tuple[Source | None, ...] = ()  # per input, in order; None if it had no footage


def analysis_path(video: Path) -> Path:
    return video.with_name(f"{video.stem}.analysis.json")


def plan_path(video: Path) -> Path:
    return video.with_name(f"{video.stem}.montage.json")


def run_trim(
    source: Path,
    *,
    output: Path | None = None,
    force: bool = False,
    keep_intermediates: bool = False,
    analyze_only: bool = False,
    cache_dir: Path | None = None,
    config: PipelineConfig | None = None,
    device: str = "cpu",
) -> Result:
    config = config or PipelineConfig()
    started = time.monotonic()
    tools = find_tools()
    info = probe(tools, source)
    times = frame_times(tools, info)
    if is_variable_rate(info.video, times):
        raise InvalidInputError(
            f"{info.path.name} has a variable frame rate (nominal {info.video.nominal_rate} "
            "fps, but its frames do not arrive at that rate), which is not supported yet. "
            "DVR recordings are constant-rate; for phone or screen captures, convert first, "
            "e.g. ffmpeg -i in.mp4 -fps_mode cfr -r 60 out.mp4"
        )
    gap_notes = _gap_warnings(info, times)
    # With analyze_only no video is written, so an existing video is no obstacle, and
    # the analysis gets a fixed name that does not depend on which videos exist.
    final = resolve_output_path(info.path, output, force or analyze_only)
    if analyze_only:
        analysis_file: Path | None = analysis_path(final if output else info.path)
    else:
        analysis_file = analysis_path(final) if keep_intermediates else None
    if analyze_only and analysis_file is not None and analysis_file.exists() and not force:
        raise OutputExistsError(f"{analysis_file} already exists; use --force to replace it")

    analysis = analyze(tools, info, config.analysis, cache_dir=cache_dir)
    warnings = [*gap_notes, *analysis.warnings]
    rate = output_rate(info)
    segments = snap_to_frames(analysis.selection.intervals, rate)
    edited_duration = expected_frame_count(segments, rate, times) / float(rate)

    encoder = None
    if not analyze_only:
        _, used = with_fallback(
            encoders(tools, device, config.encode),
            lambda encode: render_trim(
                tools, info, segments, final, force=force, config=config, times=times, encode=encode
            ),
        )
        encoder = used.video_codec
    if analysis_file is not None:
        if analysis_file.exists() and not force:
            warnings.append(f"{analysis_file.name} already exists; not replacing it (use --force)")
            analysis_file = None
        else:
            _write_analysis(analysis_file, analysis, tools, config)

    return Result(
        output=analysis_file if analyze_only and analysis_file is not None else final,
        analysis_file=analysis_file,
        from_cache=analysis.from_cache,
        original_duration=info.duration or analysis.analysed_duration,
        edited_duration=edited_duration,
        elapsed=time.monotonic() - started,
        selection=analysis.selection,
        warnings=tuple(warnings),
        encoder=encoder,
        source=analysis.source,
    )


Progress = Callable[[str, float], None]
"""Called with what is happening and the share done (0-1); may raise `CancelledError`."""


@dataclass(frozen=True)
class MontagePlan:
    """Clips analysed for a montage, every candidate shot found in them and the shots picked."""

    infos: tuple[MediaInfo, ...]  # every input, in the order given
    clips: tuple[Clip, ...]  # inputs with usable footage
    candidates: tuple[Shot, ...]
    shots: tuple[Shot, ...]  # in montage order
    config: MontageConfig
    warnings: tuple[str, ...]
    left_out: tuple[Shot, ...] = ()  # shots rated below the minimum, offered to add back
    # Goggle recordings rendered from the camera file filmed with them (`pairing.py`).
    pairs: tuple[Pair, ...] = ()

    @property
    def footage_duration(self) -> float:
        return sum(clip.analysed_duration for clip in self.clips)

    @property
    def sources(self) -> tuple[Source | None, ...]:
        """The kind of each input, in the order given; None for one without usable footage."""
        found = {clip.index: clip.source for clip in self.clips}
        return tuple(found.get(index) for index in range(len(self.infos)))


def run_montage(
    sources: Sequence[Path],
    *,
    output: Path | None = None,
    force: bool = False,
    length: float | None = None,
    keep_intermediates: bool = False,
    analyze_only: bool = False,
    cache_dir: Path | None = None,
    config: PipelineConfig | None = None,
    device: str = "cpu",
    music: Sequence[Path] = (),
    scenery: bool = True,
    min_stars: int = DEFAULT_MIN_STARS,
    vertical: bool = False,
) -> MontageResult:
    config = config or PipelineConfig()
    started = time.monotonic()
    if not sources:
        raise InvalidInputError("no input recordings given")
    tools = find_tools()
    infos = [probe(tools, source) for source in sources]  # fail early on a bad path
    tracks = [probe_audio(tools, track) for track in music]
    final = resolve_output_path(
        [info.path for info in infos], output, force or analyze_only, suffix=MONTAGE_SUFFIX
    )
    plan_file = plan_path(final) if analyze_only or keep_intermediates else None
    if analyze_only and plan_file is not None and plan_file.exists() and not force:
        raise OutputExistsError(f"{plan_file} already exists; use --force to replace it")

    plan = plan_montage(tools, infos, length=length, cache_dir=cache_dir, config=config)
    if length is None:
        plan = keep_rated(tools, plan, min_stars=min_stars, scenery=scenery, cache_dir=cache_dir)
    warnings = list(plan.warnings)
    if not plan.shots:
        raise NoFlightContentError(
            "none of the recordings has a moment worth a shot (flip, spin or close pass "
            "in clean flying)"
        )
    fit = montage_fit(plan.clips, plan.shots, vertical=vertical)
    encoder = None
    if analyze_only:
        parts = montage_parts(plan.clips, plan.shots)
        edited_duration = sum(_fitted_frames(c, s, fit) for c, s in parts) / float(fit.rate)
    else:
        edited_duration, used = with_fallback(
            encoders(tools, device, config.encode),
            lambda encode: render_montage(
                tools,
                plan.clips,
                plan.shots,
                final,
                force=force,
                encode=encode,
                music=tracks,
                vertical=vertical,
                pairs=plan.pairs,
            ),
        )
        encoder = used.video_codec
    if plan_file is not None:
        if plan_file.exists() and not force and not analyze_only:
            warnings.append(f"{plan_file.name} already exists; not replacing it (use --force)")
            plan_file = None
        else:
            document = montage_document(
                plan.infos, plan.clips, plan.shots, fit, plan.config, warnings
            )
            plan_file.write_text(json.dumps(document, indent=1), encoding="utf-8")

    return MontageResult(
        output=plan_file if analyze_only and plan_file is not None else final,
        plan_file=plan_file,
        clips=tuple(info.path for info in plan.infos),
        shots=plan.shots,
        footage_duration=plan.footage_duration,
        edited_duration=edited_duration,
        elapsed=time.monotonic() - started,
        warnings=tuple(warnings),
        encoder=encoder,
        sources=plan.sources,
    )


def lines_as_shots(lines: Sequence[Line]) -> tuple[Shot, ...]:
    """Each line as one whole shot, in montage order (recording order, then time)."""
    ordered = sorted(lines, key=lambda line: (line.clip, line.start))
    return tuple(Shot(line.clip, line.start, line.end, 0.0, line.moments) for line in ordered)


def run_lines(
    sources: Sequence[Path],
    *,
    output: Path | None = None,
    force: bool = False,
    keep_intermediates: bool = False,
    analyze_only: bool = False,
    cache_dir: Path | None = None,
    config: PipelineConfig | None = None,
    device: str = "cpu",
    music: Sequence[Path] = (),
    vertical: bool = False,
) -> MontageResult:
    """One montage of each recording's longest lines, every line played whole."""
    config = config or PipelineConfig()
    started = time.monotonic()
    if not sources:
        raise InvalidInputError("no input recordings given")
    tools = find_tools()
    infos = [probe(tools, source) for source in sources]  # fail early on a bad path
    tracks = [probe_audio(tools, track) for track in music]
    final = resolve_output_path(
        [info.path for info in infos], output, force or analyze_only, suffix=LINES_SUFFIX
    )
    plan_file = plan_path(final) if analyze_only or keep_intermediates else None
    if analyze_only and plan_file is not None and plan_file.exists() and not force:
        raise OutputExistsError(f"{plan_file} already exists; use --force to replace it")

    plan = plan_montage(tools, infos, cache_dir=cache_dir, config=config)
    modified = {clip.index: clip.info.path.stat().st_mtime for clip in plan.clips}
    lines = pick_lines([line for clip in plan.clips for line in clip.lines], config.lines, modified)
    if not lines:
        raise NoFlightContentError(no_lines_message(config.lines))
    shots = lines_as_shots(lines)
    warnings = [note for note in plan.warnings if "no flip, spin or close pass" not in note]
    for clip in plan.clips:
        if not any(line.clip == clip.index for line in lines):
            warnings.append(
                f"{clip.info.path.name}: no line found, so it has no part in the montage"
            )
    fit = montage_fit(plan.clips, shots, vertical=vertical)
    encoder = None
    if analyze_only:
        parts = montage_parts(plan.clips, shots)
        edited_duration = sum(_fitted_frames(c, s, fit) for c, s in parts) / float(fit.rate)
    else:
        edited_duration, used = with_fallback(
            encoders(tools, device, config.encode),
            lambda encode: render_montage(
                tools,
                plan.clips,
                shots,
                final,
                force=force,
                encode=encode,
                music=tracks,
                vertical=vertical,
                pairs=plan.pairs,
            ),
        )
        encoder = used.video_codec
    if plan_file is not None:
        if plan_file.exists() and not force and not analyze_only:
            warnings.append(f"{plan_file.name} already exists; not replacing it (use --force)")
            plan_file = None
        else:
            document = montage_document(plan.infos, plan.clips, shots, fit, plan.config, warnings)
            document["lines"] = [
                {
                    "clip": line.clip,
                    "source": plan.infos[line.clip].path.name,
                    "start": round(line.start, 3),
                    "end": round(line.end, 3),
                    "events": line.events,
                    "active": round(line.active_s, 2),
                    "ended_by": line.ended_by.value,
                }
                for line in lines
            ]
            plan_file.write_text(json.dumps(document, indent=1), encoding="utf-8")

    return MontageResult(
        output=plan_file if analyze_only and plan_file is not None else final,
        plan_file=plan_file,
        clips=tuple(info.path for info in plan.infos),
        shots=shots,
        footage_duration=plan.footage_duration,
        edited_duration=edited_duration,
        elapsed=time.monotonic() - started,
        warnings=tuple(warnings),
        encoder=encoder,
        lines=lines,
        sources=plan.sources,
    )


def plan_montage(
    tools: Tools,
    infos: Sequence[MediaInfo],
    *,
    length: float | None = None,
    cache_dir: Path | None = None,
    config: PipelineConfig | None = None,
    progress: Progress | None = None,
    workers: int | None = None,
) -> MontagePlan:
    """Analyse every clip and pick the montage's shots. ``plan.shots`` may be empty.

    Clips are analysed in parallel processes (``workers``, default from the CPU count);
    each one's result is the same as when analysed alone.
    """
    config = config or PipelineConfig()
    montage_config = config.montage
    if length is not None:
        if length <= 0:
            raise InvalidInputError("--length must be a positive number of seconds")
        montage_config = dataclasses.replace(montage_config, length_s=length)
    warnings: dict[int, list[str]] = {}
    jobs: list[ClipJob] = []
    seen: set[Path] = set()
    for index, info in enumerate(infos):
        if info.path.resolve() in seen:
            warnings[index] = [f"{info.path.name} was given more than once; using it once"]
            continue
        seen.add(info.path.resolve())
        jobs.append(ClipJob(tools, info, index, config, montage_config, cache_dir))
    count = min(len(jobs), workers if workers is not None else default_workers())
    if count > 1:
        results = _plan_in_processes(jobs, count, progress)
    else:
        results = []
        for number, job in enumerate(jobs):
            text = f"Analysing {job.info.path.name}"
            results.append(_plan_clip(job, _clip_progress(progress, text, number, len(jobs))))
    return combine_clips(infos, results, montage_config, warnings)


def combine_clips(
    infos: Sequence[MediaInfo],
    results: Sequence[ClipResult],
    config: MontageConfig,
    warnings: dict[int, list[str]] | None = None,
) -> MontagePlan:
    """The montage plan from clips analysed one by one; ``results[i].index`` is the
    clip's place in ``infos``. ``warnings`` adds notes per clip index."""
    notes = {index: list(lines) for index, lines in (warnings or {}).items()}
    clips: list[Clip] = []
    candidates: list[Shot] = []
    for result in results:
        notes[result.index] = list(result.warnings)
        if result.clip is not None:
            clips.append(result.clip)
        candidates.extend(result.candidates)
    clips.sort(key=lambda clip: clip.index)
    pairs = tuple(pair_recordings([r for clip in clips if (r := _recording(clip)) is not None]))
    clips, candidates = with_camera_gyro(clips, candidates, pairs)
    # A paired camera file is the goggle recording's better picture, not more shots.
    shown = {pair.camera for pair in pairs}
    candidates = [shot for shot in candidates if shot.clip not in shown]
    for pair in pairs:
        names = infos[pair.goggle].path.name, infos[pair.camera].path.name
        notes.setdefault(pair.goggle, []).append(
            f"{names[0]} is shown from {names[1]}, filmed on the same flight "
            f"({pair.alignment.offset:+.2f} s)"
        )
    return MontagePlan(
        infos=tuple(infos),
        clips=tuple(clips),
        candidates=tuple(candidates),
        shots=pick_shots(candidates, len(infos), config),
        config=config,
        warnings=tuple(note for index in sorted(notes) for note in notes[index]),
        pairs=pairs,
    )


ALTITUDE_GAP_S = 1.0  # the altitude blinks: across longer gaps it is not known
PAIRED = "paired gyro"  # `Attitude.source` of goggle turns taken from the camera's gyro


def known_readings(
    readings: Mapping[float, tuple[Any, float] | None],
) -> list[GravityReading]:
    """The gravity readings there are, in order of time."""
    return [
        (t, (float(up[0]), float(up[1]), float(up[2])), float(uncertainty))
        for t, reading in sorted(readings.items())
        if reading is not None
        for up, uncertainty in [reading]
    ]


def picture_view(
    cuts: CutMap,
    gravity: Mapping[float, tuple[Any, float] | None],
    turned: Mapping[float, tuple[Any, float] | None],
) -> View:
    """What a recording without a gyro log tells of the quad's attitude: the flow's
    turning, GeoCalib's gravity readings (``turned``: from the picture turned a quarter)
    and the OSD throttle."""
    signals = cuts.signals
    onto = signals.onto
    count = len(signals.rotation)
    throttle = None
    if signals.throttle is not None and len(signals.throttle.values):
        times = np.arange(count) / cuts.fps
        source = np.arange(len(signals.throttle.values)) / signals.throttle.fps
        throttle = np.interp(times, source, signals.throttle.values, left=np.nan, right=np.nan)

    view = View(
        signals.rotation / RULES_SCALE,
        cuts.fps,
        signals.confidence,
        gravity=known_readings(gravity),
        turned_gravity=known_readings(turned),
        ground=[] if onto is None else off_the_ground(onto, signals.confidence, cuts.fps),
        throttle=throttle,
        climb=climbing(signals.altitude, count, cuts.fps),
        reads=READS,
    )
    tilt, _ = tilt_of(view.turning, view.confidence, view.fps)
    return dataclasses.replace(view, uptilt=tilt)


def climbing(altitude: osd.Reading | None, count: int, fps: float) -> NDArray[np.float64] | None:
    """How fast (m/s) the quad climbed at each of ``count`` frames by the altitude on
    screen; NaN where it went unread for over `ALTITUDE_GAP_S`."""
    if altitude is None:
        return None
    known = np.flatnonzero(np.isfinite(altitude.values))
    if len(known) < 2:
        return None
    times = np.arange(count) / fps
    read = known / altitude.fps
    steps = np.diff(np.interp(np.append(times, times[-1:] + 1 / fps), read, altitude.values[known]))
    after = np.searchsorted(read, times, side="right")
    inside = (after > 0) & (after < len(read))
    gap = np.where(inside, read[after.clip(max=len(read) - 1)] - read[after - 1], np.inf)
    return np.asarray(np.where(gap <= ALTITUDE_GAP_S, steps * fps, np.nan), dtype=np.float64)


def true_middle(signals: ClipSignals) -> NDArray[np.float64] | None:
    """How the middle of the picture moved (deg/s right and down), its lens accounted for."""
    if signals.middle is None:
        return None
    share = FLOW_READS if signals.lens is None else signals.lens.centre
    return np.asarray(signals.middle / share, dtype=np.float64)


def picture_tracks(
    views: Mapping[int, View], cuts: Mapping[int, CutMap], pairs: Sequence[Pair]
) -> dict[int, Track]:
    """The quad's attitude through each recording without a gyro log, by clip index
    (`trickreader.track`). Two recordings of one flight are read together, and each alone."""

    def seen(view: View, index: int) -> Track:
        signals = cuts[index].signals
        return view.track().seeing(
            cuts[index].fps, signals.approach, true_middle(signals), signals.way
        )

    alone = {index: seen(view, index) for index, view in views.items()}
    tracks = dict(alone)
    for pair in pairs:
        shift = pair.alignment.offset  # camera time = goggle time + shift
        for own, other, late in (
            (pair.goggle, pair.camera, shift),
            (pair.camera, pair.goggle, -shift),
        ):
            if own not in views or other not in views:
                continue
            both = together(views[own], views[other], late)
            if both is not None:
                if not tilt_of(views[own].turning, views[own].confidence, views[own].fps)[1]:
                    # Alone it could not tell how far it is tilted up; the two together can.
                    alone[own] = seen(dataclasses.replace(views[own], uptilt=both.uptilt), own)
                theirs = alone[other]
                moved = dataclasses.replace(theirs, start=theirs.start - late)
                tracks[own] = dataclasses.replace(seen(both, own), others=(alone[own], moved))
    return tracks


def with_camera_gyro(
    clips: Sequence[Clip], shots: Sequence[Shot], pairs: Sequence[Pair]
) -> tuple[list[Clip], list[Shot]]:
    """A goggle recording paired with a camera that logged its gyro takes the gyro's
    turns, moved to the goggles' time, and its flips are named from them (`gyro.py`)."""
    by_index = {clip.index: clip for clip in clips}
    given: dict[int, attitude.Attitude] = {}
    tracks: dict[int, Track] = {}
    for pair in pairs:
        camera, goggle = by_index.get(pair.camera), by_index.get(pair.goggle)
        if camera is None or goggle is None or camera.cuts is None or goggle.cuts is None:
            continue
        found = camera.cuts.signals.attitude
        if found is None or found.source != "gyro":
            continue
        shift = pair.alignment.offset  # camera time = goggle time + shift
        turns = tuple(
            dataclasses.replace(t, start=t.start - shift, end=t.end - shift) for t in found.turns
        )
        given[goggle.index] = dataclasses.replace(found, turns=turns, source=PAIRED)
        if camera.cuts.signals.track is not None:
            tracks[goggle.index] = dataclasses.replace(
                camera.cuts.signals.track, start=camera.cuts.signals.track.start - shift
            )
    if not given:
        return list(clips), list(shots)
    result = []
    for clip in clips:
        found = given.get(clip.index)
        if found is not None and clip.cuts is not None:
            signals = dataclasses.replace(
                clip.cuts.signals, attitude=found, track=tracks.get(clip.index)
            )
            clip = dataclasses.replace(clip, cuts=dataclasses.replace(clip.cuts, signals=signals))
        result.append(clip)
    renamed = []
    for shot in shots:
        found = given.get(shot.clip)
        cuts = by_index[shot.clip].cuts if shot.clip in by_index else None
        if found is None or cuts is None:
            renamed.append(shot)
            continue
        moments = tuple(named_by(m, found) for m in shot.moments)
        signals = dataclasses.replace(cuts.signals, attitude=found)
        quality = (
            rate_shot(shot.start, shot.end, [(m.time, m.name) for m in moments], signals)
            if shot.quality is not None
            else None
        )
        renamed.append(dataclasses.replace(shot, moments=moments, quality=quality))
    return result, renamed


def _recording(clip: Clip) -> Recording | None:
    """What pairing needs from an analysed clip; None without measurements or a kind."""
    if clip.cuts is None or clip.source is None:
        return None
    signals = clip.cuts.signals
    try:
        start: float | None = clip.info.path.stat().st_mtime - clip.analysed_duration
    except OSError:
        start = None
    return Recording(
        clip.index,
        clip.source.kind is SourceKind.ACTION_CAM,
        start,
        clip.analysed_duration,
        turning(signals.rotation),
        signals.fps,
    )


def shown_from_camera(
    clips: Sequence[Clip], shots: Sequence[Shot], pairs: Sequence[Pair]
) -> list[Shot]:
    """``shots`` with every shot of a paired goggle recording moved to its camera file,
    where the camera filmed it; a shot the camera did not cover stays on the goggles."""
    by_index = {clip.index: clip for clip in clips}
    moved = []
    for shot in shots:
        pair = next((p for p in pairs if p.goggle == shot.clip), None)
        camera = by_index.get(pair.camera) if pair is not None else None
        if pair is None or camera is None:
            moved.append(shot)
            continue
        offset = pair.alignment.offset
        start, end = shot.start + offset, shot.end + offset
        if start < 0 or end > camera.analysed_duration:
            moved.append(shot)
            continue
        moments = tuple(dataclasses.replace(m, time=m.time + offset) for m in shot.moments)
        moved.append(
            dataclasses.replace(shot, clip=camera.index, start=start, end=end, moments=moments)
        )
    return moved


def is_cached(tools: Tools, info: MediaInfo, cache_dir: Path, config: PipelineConfig) -> bool:
    """Whether ``info`` has measurements in ``cache_dir`` for the current settings."""
    from fpvedit.analysis import cache_path

    try:
        return cache_path(cache_dir, tools, info, config.analysis).is_file()
    except OSError:
        return False


def _rated_without_picture(
    tools: Tools, infos: Sequence[MediaInfo], rated: Sequence[RatedShot]
) -> tuple[list[MediaInfo], dict[int, Shot]]:
    """The recordings and shots (by index in ``rated``) whose picture is still unseen."""
    infos = list(infos)
    where = {info.path.resolve(): index for index, info in enumerate(infos)}
    extra: dict[int, Shot] = {}
    for index, shot in enumerate(rated):
        if shot.quality.picture is not None or shot.recording is None:
            continue
        path = shot.recording
        try:
            key = path.resolve()
            if key not in where:
                infos.append(probe(tools, path))
                where[key] = len(infos) - 1
        except (FPVEditError, OSError):
            continue  # moved or deleted since it was rated: learned without its picture
        extra[index] = Shot(where[key], shot.start, shot.start + shot.duration, 0.0, ())
    return infos, extra


def taste_predictor(
    infos: Sequence[MediaInfo], ratings: Ratings, model: Taste
) -> Callable[[Shot], float | None]:
    def stars(shot: Shot) -> float | None:
        given = ratings.stars(infos[shot.clip].path, shot)
        if given is not None:
            return float(given)
        if shot.quality is None:
            return None
        return model.predict(shot.quality, [m.name for m in shot.moments], shot.duration)

    return stars


def keep_rated(
    tools: Tools,
    plan: MontagePlan,
    *,
    min_stars: int = DEFAULT_MIN_STARS,
    scenery: bool = True,
    cache_dir: Path | None = None,
    device: str = "auto",
    ratings: Ratings | None = None,
    progress: Progress | None = None,
) -> MontagePlan:
    """Keep the shots rated ``min_stars`` or more (`rating.py`); the rest are left out and
    can be added back. If no shot reaches ``min_stars``, the best-rated ones are kept.

    With ``scenery`` and the ``ml`` extra, the image model (in its own process) first adds
    its small indoor/outdoor nudge and what is in the picture to each rating. With the
    pilot's own ``ratings``, a taste is learned from them (`taste.py`): shots they rated
    keep their own stars, the others get the stars it predicts. Their rated shots' pictures
    are seen in the same pass (once; the frames are cached).
    """
    from fpvedit import scenery as scenery_model

    if not plan.shots:
        return plan
    notes = list(plan.warnings)
    if scenery and attitude.available():
        try:
            plan = measure_turns(tools, plan, cache_dir=cache_dir, device=device, progress=progress)
        except FPVEditError as exc:
            notes.append(f"the tricks' turns could not be measured: {exc}")
    elif scenery:
        notes.append(
            "the gravity model is not installed (uv sync --extra ml), so trick names come "
            "from the flow alone"
        )
    shots = plan.shots
    rated = ratings.rated_shots() if ratings is not None else []
    if scenery and scenery_model.available():
        try:
            infos, extra = _rated_without_picture(tools, plan.infos, rated)
            scenes = scenery_model.score_shots_in_process(
                tools,
                infos,
                [*shots, *extra.values()],
                cache_dir=cache_dir,
                device=device,
                progress=progress,
            )
            shots = tuple(
                dataclasses.replace(
                    s,
                    quality=dataclasses.replace(
                        s.quality, indoorness=scene.indoorness, picture=scene.picture
                    ),
                )
                if s.quality is not None
                else s
                for s, scene in zip(shots, scenes[: len(shots)], strict=True)
            )
            seen = dict(zip(extra, scenes[len(shots) :], strict=True))
            rated = [
                dataclasses.replace(
                    r, quality=dataclasses.replace(r.quality, picture=seen[i].picture)
                )
                if i in seen
                else r
                for i, r in enumerate(rated)
            ]
        except FPVEditError as exc:
            notes.append(f"the image model could not run: {exc}")
    elif scenery:
        notes.append(
            "the image model is not installed (uv sync --extra ml), so the ratings do not "
            "include scenery"
        )
    candidates = plan.candidates
    if ratings is not None:
        stars_for = taste_predictor(plan.infos, ratings, Taste.fit(rated))

        def tasted(found: tuple[Shot, ...]) -> tuple[Shot, ...]:
            return tuple(
                dataclasses.replace(s, quality=dataclasses.replace(s.quality, taste=stars_for(s)))
                if s.quality is not None
                else s
                for s in found
            )

        # The candidates too, so the shots offered to add are ordered by the same taste.
        shots, candidates = tasted(shots), tasted(candidates)
    stars = [s.quality.stars if s.quality is not None else 3 for s in shots]
    bar = min(min_stars, max(stars))
    kept = tuple(s for s, n in zip(shots, stars, strict=True) if n >= bar)
    left_out = tuple(s for s, n in zip(shots, stars, strict=True) if n < bar)
    if left_out:
        notes.append(
            f"left out {len(left_out)} shot(s) rated below {bar} stars; they can be added back"
        )
    return dataclasses.replace(
        plan, candidates=candidates, shots=kept, left_out=left_out, warnings=tuple(notes)
    )


SPIN_READING_S = 0.5  # gravity is read about this often through a slow lens spin ...
SPIN_MOST = 12  # ... at most this many times a spin


def spin_readings(start: float, end: float) -> int:
    """How many times to read gravity through a lens spin from ``start`` to ``end`` s."""
    return int(min(SPIN_MOST, max(3, round((end - start) / SPIN_READING_S) + 1)))


def lens_spins(cuts: CutMap) -> list[tuple[float, float]]:
    """The slow, steady spins about the lens in a clip, in seconds. Unusable footage is
    included: its spins are few and cheap to read, and a part cut later may show them."""
    signals = cuts.signals
    lens = trippy_frames(
        np.nan_to_num(signals.rotation),
        np.nan_to_num(signals.confidence),
        np.nan_to_num(signals.approach),
        signals.fps,
    )
    return [(start / cuts.fps, end / cuts.fps) for start, end in runs(lens)]


def levelled(
    tools: Tools,
    infos: Mapping[int, MediaInfo],
    views: Mapping[int, View],
    cuts: Mapping[int, CutMap],
    cache_dir: Path | None,
    device: str,
    progress: Progress | None,
) -> dict[int, View]:
    """``views`` with gravity read again where the quad turned, from each picture drawn as a
    level camera would have taken it (`attitude.upright_view`)."""
    guesses = {
        i: view.guesses(attitude.grid_times(cuts[i].signals.rotation, cuts[i].fps)[0])
        for i, view in views.items()
    }
    asked = [
        attitude.Wanted(
            infos[i],
            [t for t, _ in found],
            extra=True,
            guesses=[up for _, up in found],
            lens=cuts[i].signals.lens,
        )
        for i, found in guesses.items()
    ]
    if not any(one.times for one in asked):
        return dict(views)
    read = attitude.read_gravity_in_process(
        tools, asked, cache_dir=cache_dir, device=device, progress=progress
    )
    return {
        i: dataclasses.replace(view, level_gravity=known_readings(found))
        for (i, view), found in zip(views.items(), read, strict=True)
    }


def measure_turns(
    tools: Tools,
    plan: MontagePlan,
    *,
    cache_dir: Path | None = None,
    device: str = "auto",
    progress: Progress | None = None,
) -> MontagePlan:
    """Measure each clip's fast turns with gravity (`attitude.py`, in its own process), then
    name the flips by what was measured and rate their shots again."""
    clips = [
        (c, c.cuts)
        for c in plan.clips
        if c.cuts is not None
        and (c.cuts.signals.attitude is None or c.cuts.signals.attitude.source != PAIRED)
    ]  # paired goggle recordings take their cameras' turns again at the end
    wanted: list[attitude.Wanted] = []
    grids: dict[int, list[attitude.Wanted]] = {}
    spinning: dict[int, list[tuple[float, float]]] = {}
    for clip, cuts in clips:
        # A slow spin about the lens is a trippy spin when the camera looks up and a
        # tornado dive when it looks down (`attitude.spin_look`): read gravity through it.
        spinning[clip.index] = lens_spins(cuts)
        through = {
            round(t, 2)
            for start, end in spinning[clip.index]
            for t in np.linspace(start, end, spin_readings(start, end))
        }
        logged = cuts.signals.attitude
        if logged is not None and logged.source == "gyro":
            # The gyro measured the turns exactly; gravity is read only before the ones
            # about the quad's yaw axis, to see if it was on its side (a makita flip).
            befores = {
                round(t.start - pad, 2)
                for t in logged.turns
                if attitude.yawing(logged, t)
                for pad in attitude.AttitudeConfig().pads_s
                if t.start - pad >= 0
            }
            wanted.append(attitude.Wanted(clip.info, sorted(befores | through)))
            continue
        spans = attitude.fast_turns(cuts.signals.rotation, cuts.fps)
        around = sorted({*attitude.anchor_times(spans, cuts.fps), *through})
        wanted.append(attitude.Wanted(clip.info, around))
        if cuts.signals.track is None:
            # Which way was up all the way through, tricks included: every other reading and
            # those from the turned picture only where they are quick to have.
            busy, calm = attitude.grid_times(cuts.signals.rotation, cuts.fps)
            grids[clip.index] = [
                attitude.Wanted(clip.info, sorted([*calm, *busy[::2]])),
                attitude.Wanted(clip.info, busy[1::2], extra=True),
                attitude.Wanted(clip.info, busy, turned=True, extra=True),
            ]
    asked = [*wanted, *(one for grid in grids.values() for one in grid)]
    if not any(one.times for one in asked):
        return plan
    read = attitude.read_gravity_in_process(
        tools, asked, cache_dir=cache_dir, device=device, progress=progress
    )
    readings, rest = read[: len(wanted)], iter(read[len(wanted) :])
    through_all = {index: [next(rest) for _ in grid] for index, grid in grids.items()}
    measured: dict[int, CutMap] = {}
    views: dict[int, View] = {}
    for (clip, cuts), gravity in zip(clips, readings, strict=True):
        logged = cuts.signals.attitude
        if logged is not None and logged.source == "gyro":
            rates = np.nan_to_num(cuts.signals.rotation) / RULES_SCALE
            found = attitude.with_side_yaw(logged, rates, cuts.fps, gravity)
        else:
            found = attitude.measure(cuts.signals.rotation, cuts.fps, gravity)
        looks = tuple(
            (t, float(up[2]))
            for t, reading in sorted(gravity.items())
            if reading is not None
            for up, _ in [reading]
            if any(start - 0.01 <= t <= end + 0.01 for start, end in spinning[clip.index])
        )
        found = dataclasses.replace(found, looks=looks)
        signals = dataclasses.replace(cuts.signals, attitude=found)
        if signals.track is None:
            plain, between, turned = through_all[clip.index]
            views[clip.index] = picture_view(
                cuts,
                {**gravity, **plain, **between},
                turned,
            )
        measured[clip.index] = dataclasses.replace(cuts, signals=signals)
    infos = {clip.index: clip.info for clip, _ in clips}
    views = levelled(tools, infos, views, measured, cache_dir, device, progress)
    turns = {i: comeback.turns_to_check(strokes(view.track())) for i, view in views.items()}
    scenes = comeback.find_all(
        tools,
        [(infos[i], turns[i], measured[i].signals.lens) for i in views],
        cache_dir=cache_dir,
        progress=progress,
    )
    views = {
        i: dataclasses.replace(view, scenes=same)
        for (i, view), same in zip(views.items(), scenes, strict=True)
    }
    for index, track in picture_tracks(views, measured, plan.pairs).items():
        signals = dataclasses.replace(measured[index].signals, track=track)
        measured[index] = dataclasses.replace(measured[index], signals=signals)

    def named(moment: Moment, found: attitude.Attitude, clip: int) -> Moment:
        inside = next(
            (
                (start, end)
                for start, end in spinning.get(clip, ())
                if start - 0.05 <= moment.time <= end + 0.05
            ),
            None,
        )
        if inside is not None and moment.trick in SPIN_PARTS:
            # Every turn in the spin is the spin, so they share its name.
            spun = spin_name(attitude.spin_look(found, *inside))
            if spun is not None:
                return dataclasses.replace(moment, trick=spun)
        return named_by(moment, found)

    def again(shots: tuple[Shot, ...]) -> tuple[Shot, ...]:
        result = []
        for shot in shots:
            cuts = measured.get(shot.clip)
            found = cuts.signals.attitude if cuts is not None else None
            if cuts is None or found is None or shot.quality is None:
                result.append(shot)
                continue
            moments = tuple(named(m, found, shot.clip) for m in shot.moments)
            quality = rate_shot(
                shot.start, shot.end, [(m.time, m.name) for m in moments], cuts.signals
            )
            result.append(dataclasses.replace(shot, moments=moments, quality=quality))
        return tuple(result)

    clips_now = [
        dataclasses.replace(c, cuts=measured[c.index]) if c.index in measured else c
        for c in plan.clips
    ]
    groups = (again(plan.shots), again(plan.candidates), again(plan.left_out))
    if plan.pairs:
        # Goggle recordings take their cameras' turns again, now with makita flips seen.
        flat = [shot for group in groups for shot in group]
        clips_now, flat = with_camera_gyro(clips_now, flat, plan.pairs)
        sizes = [len(group) for group in groups]
        groups = (
            tuple(flat[: sizes[0]]),
            tuple(flat[sizes[0] : sizes[0] + sizes[1]]),
            tuple(flat[sizes[0] + sizes[1] :]),
        )
    return dataclasses.replace(
        plan,
        clips=tuple(clips_now),
        shots=groups[0],
        candidates=groups[1],
        left_out=groups[2],
    )


# Each analysis runs one FFmpeg decode (multi-threaded), one Python process and that one's
# helpers (`stretches.HELPERS`); a quarter of the logical CPUs keeps them all fed without
# oversubscribing.
CPUS_PER_ANALYSIS = 4


def default_workers() -> int:
    return max(1, (os.cpu_count() or 1) // CPUS_PER_ANALYSIS)


@dataclass(frozen=True)
class ClipJob:
    tools: Tools
    info: MediaInfo
    index: int
    config: PipelineConfig
    montage: MontageConfig
    cache_dir: Path | None


@dataclass(frozen=True)
class ClipResult:
    index: int
    clip: Clip | None  # None when the clip has nothing usable
    candidates: tuple[Shot, ...]
    warnings: tuple[str, ...]

    def moved_to(self, index: int) -> ClipResult:
        """The same result for the clip at ``index`` of a montage's clip list."""
        return ClipResult(
            index,
            dataclasses.replace(
                self.clip,
                index=index,
                lines=tuple(dataclasses.replace(line, clip=index) for line in self.clip.lines),
            )
            if self.clip is not None
            else None,
            tuple(dataclasses.replace(shot, clip=index) for shot in self.candidates),
            self.warnings,
        )


def _osd_readings(
    tools: Tools,
    info: MediaInfo,
    analysis: Analysis,
    cache_dir: Path | None,
    config: AnalysisConfig,
) -> osd.Readings:
    """The throttle and altitude on screen (`osd.py`), cached beside the recording's
    measurements with their own version, so reading them never invalidates those."""
    path = None
    if cache_dir is not None:
        try:
            measured = cache_path(cache_dir, tools, info, config)
            path = measured.with_name(
                measured.name.replace(".measurements.npz", f".osd-v{osd.VERSION}.npz")
            )
        except OSError:
            path = None
    if path is not None and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                fps = float(data["fps"])
                throttle, altitude = (
                    np.asarray(data[name], dtype=np.float64) for name in ("throttle", "altitude")
                )
                return osd.Readings(
                    osd.Throttle(fps, throttle) if throttle.size else None,
                    osd.Reading(fps, altitude) if altitude.size else None,
                )
        except (OSError, ValueError, KeyError):
            pass  # damaged: read it again
    read = osd.read_osd(tools, info, analysis.area)
    if path is not None:
        empty = np.zeros(0)
        with contextlib.suppress(OSError):  # an unwritable cache only costs reading it again
            np.savez(
                path,
                fps=osd.FPS,
                throttle=read.throttle.values if read.throttle else empty,
                altitude=read.altitude.values if read.altitude else empty,
            )
    return read


def _frame_times(
    tools: Tools, info: MediaInfo, cache_dir: Path | None, config: AnalysisConfig
) -> NDArray[np.float64] | None:
    """`frame_times`, cached beside the recording's measurements: listing every packet of
    a large recording on a network drive takes a minute or more, which made a measured
    clip as slow to open again as a new one."""
    path = None
    if cache_dir is not None:
        try:
            measured = cache_path(cache_dir, tools, info, config)
            path = measured.with_name(measured.name.replace(".measurements.npz", ".times.npz"))
        except OSError:
            path = None
    if path is not None and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                values = np.asarray(data["times"], dtype=np.float64)
                return values if values.size else None
        except (OSError, ValueError, KeyError):
            pass  # damaged: list them again
    times = frame_times(tools, info)
    if path is not None:
        with contextlib.suppress(OSError):  # an unwritable cache only costs listing again
            np.savez(path, times=times if times is not None else np.zeros(0))
    return times


def _plan_clip(job: ClipJob, step: Callable[[float], None]) -> ClipResult:
    """Analyse one clip and find its candidate shots (runs in a worker process)."""
    tools, info, name = job.tools, job.info, job.info.path.name
    step(0.0)
    try:
        times = _frame_times(tools, info, job.cache_dir, job.config.analysis)
    except InvalidInputError as exc:
        return ClipResult(job.index, None, (), (f"{exc}; it was left out",))
    if is_variable_rate(info.video, times):
        warning = (
            f"{name} has a variable frame rate and was left out; convert it first, e.g. "
            "ffmpeg -i in.mp4 -fps_mode cfr -r 60 out.mp4"
        )
        return ClipResult(job.index, None, (), (warning,))
    try:
        analysis = analyze(tools, info, job.config.analysis, cache_dir=job.cache_dir, progress=step)
    except NoFlightContentError as exc:
        return ClipResult(job.index, None, (), (f"{name}: nothing usable ({exc})",))
    warnings = [f"{name}: {note}" for note in (*_gap_warnings(info, times), *analysis.warnings)]
    shown = (
        _osd_readings(tools, info, analysis, job.cache_dir, job.config.analysis)
        if analysis.source.kind.has_osd
        else osd.Readings()  # an action camera has no OSD to read
    )
    # The flight (arming, crashes) is found from the picture; the turns, where the camera
    # logged its gyro, from the gyro.
    measured, covered, notes, track = gyro_measurements(info, analysis.measurements)
    warnings.extend(f"{name}: {note}" for note in notes)
    cuts = cut_map(measured, analysis.selection, job.montage, job.config.selection, shown.throttle)
    cuts = dataclasses.replace(
        cuts, signals=dataclasses.replace(cuts.signals, altitude=shown.altitude)
    )
    if track is not None:
        seen = cuts.signals
        track = track.seeing(cuts.fps, seen.approach, true_middle(seen), seen.way)
        cuts = dataclasses.replace(cuts, signals=dataclasses.replace(seen, track=track))
    moments = find_moments(measured, cuts.usable, job.montage)
    if covered is not None:
        found_turns = gyro.gyro_attitude(cuts.signals.rotation, cuts.fps, covered=covered)
        cuts = dataclasses.replace(
            cuts, signals=dataclasses.replace(cuts.signals, attitude=found_turns)
        )
        moments = [named_by(m, found_turns) for m in moments]
    found = candidate_shots(
        job.index,
        measured,
        analysis.selection,
        job.montage,
        job.config.selection,
        cuts,
        moments,
    )
    if not found:
        warnings.append(f"{name}: no flip, spin or close pass to build a shot around")
    lines = find_lines(job.index, cuts, moments, job.config.lines, job.montage)
    clip = Clip(job.index, info, times, analysis.analysed_duration, cuts, lines, analysis.source)
    return ClipResult(job.index, clip, tuple(found), tuple(warnings))


def gyro_measurements(
    info: MediaInfo, measurements: Measurements
) -> tuple[Measurements, NDArray[np.bool_] | None, list[str], Track | None]:
    """``measurements`` with the turning read from the camera's gyro log beside the
    recording (`gyro.py`), the frames the log covers (None when it was not read), notes
    for the pilot, and the quad's attitude track from the log (`trickreader.track`)."""
    path = gyro.gyro_log_path(info.path)
    if path is None:
        return measurements, None, [], None
    fallback = "tricks are read from the picture"
    try:
        log = gyro.read_gyro_log(path)
    except gyro.GyroLogError as exc:
        return measurements, None, [f"{exc}; {fallback}"], None
    axes = gyro.find_axes(log, measurements)
    if axes is None:
        note = f"{path.name}'s axes do not match the picture; {fallback}"
        return measurements, None, [note], None
    fit = gyro.sync(log, axes, measurements)
    if fit.beyond > fit.windows:
        note = f"{path.name} does not line up with the picture (is it another flight's log?)"
        return measurements, None, [f"{note}; {fallback}"], None
    how = (
        f"lined up with the picture at {fit.offset * 1000:+.0f} ms"
        if fit.windows
        else f"the picture could not be followed, so the camera's usual "
        f"{fit.offset * 1000:+.0f} ms was used"
    )
    notes = [f"tricks are read from the gyro log {path.name} ({how})"]
    if log.clipped:
        notes.append(
            f"{path.name}: the gyro hit its limit {log.clipped} times, so the fastest "
            "turns may read a little short"
        )
    if log.skipped:
        notes.append(f"{path.name}: {log.skipped} damaged lines were skipped")
    covered = gyro.coverage(measurements, log, fit)
    if not covered.all():
        notes.append(
            f"{path.name} covers {covered.mean():.0%} of the recording; the rest is read "
            "from the picture"
        )
    if log.accel is None:
        notes.append(
            f"{path.name} has no accelerometer readings, so tricks that depend on which way "
            "is up are not named"
        )
    return gyro.with_gyro(measurements, log, fit), covered, notes, gyro.track_of(log, fit)


def named_by(moment: Moment, found: attitude.Attitude) -> Moment:
    """A flip ``moment`` named from the turn ``found`` measured at it (gravity or gyro);
    patterns over several turns (tic-toc, power loop) keep their names."""
    if moment.kind is not MomentKind.FLIP or moment.trick in PATTERNS:
        return moment
    turn = found.turn_at(moment.time)
    # A makita flip's net turn is about the vertical, which gravity cannot settle, but
    # gravity carried through it still sees it was on its side.
    if turn is None or not (turn.checked or turn.side_yaw >= TrickConfig().makita_side_deg):
        return moment
    return dataclasses.replace(moment, trick=name_measured(turn, found))


def plan_in_worker(job: ClipJob, shares: Any, stop: Any) -> ClipResult:
    """`_plan_clip` in a worker process: progress goes to ``shares``, ``stop`` cancels."""

    def step(share: float) -> None:
        if stop.is_set():
            raise CancelledError("cancelled")
        shares.put((job.index, share))

    return _plan_clip(job, step)


def _plan_in_processes(
    jobs: Sequence[ClipJob], workers: int, progress: Progress | None
) -> list[ClipResult]:
    """Run `_plan_clip` for every job in ``workers`` processes, reporting their progress
    weighted by clip length. If ``progress`` raises, the workers stop and it propagates."""
    weights = {job.index: job.info.duration or 1.0 for job in jobs}
    total = sum(weights.values())
    done = dict.fromkeys(weights, 0.0)
    context = multiprocessing.get_context("spawn")  # the same on Windows and Linux
    with context.Manager() as manager:
        shares, stop = manager.Queue(), manager.Event()
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            futures = [pool.submit(plan_in_worker, job, shares, stop) for job in jobs]
            try:
                while not all(future.done() for future in futures):
                    for future in futures:
                        if future.done() and future.exception() is not None:
                            future.result()  # raise a worker's error now
                    try:
                        index, share = shares.get(timeout=0.25)
                        done[index] = share
                    except queue.Empty:
                        pass
                    if progress is not None:
                        running = sum(1 for f in futures if f.running())
                        text = f"Analysing {len(jobs)} clips ({running} at a time)"
                        progress(text, sum(weights[i] * done[i] for i in done) / total)
                return [future.result() for future in futures]
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise


def _clip_progress(
    progress: Progress | None, text: str, index: int, count: int
) -> Callable[[float], None]:
    def step(share: float) -> None:
        if progress is not None:
            progress(text, (index + share) / max(1, count))

    return step


# Shots of one clip further apart than this are rendered as separate parts (each seeks).
PART_GAP_S = 20.0


def montage_parts(
    clips: Sequence[Clip], shots: Sequence[Shot]
) -> list[tuple[Clip, tuple[Interval, ...]]]:
    """Shots grouped into render parts, in montage order.

    A part reads its clip once and keeps frames in recording order, so it is a run of
    consecutive shots from one clip that go forward in time without overlapping. Shots
    far apart get parts of their own, since seeking to a shot is faster than decoding up
    to it. Reordered shots make more parts.
    """
    by_index = {clip.index: clip for clip in clips}
    runs: list[tuple[Clip, list[Shot]]] = []
    for shot in shots:
        if shot.clip not in by_index:
            raise InvalidInputError(f"shot {shot.start:.1f}-{shot.end:.1f} s has no clip")
        previous = runs[-1][1][-1] if runs and runs[-1][0].index == shot.clip else None
        if previous is not None and 0 <= shot.start - previous.end < PART_GAP_S:
            runs[-1][1].append(shot)
        else:
            runs.append((by_index[shot.clip], [shot]))
    return [
        (clip, snap_to_frames([s.interval for s in run], output_rate(clip.info)))
        for clip, run in runs
    ]


def _scored_parts(
    clip: Clip,
    segments: Sequence[Interval],
    clips: Mapping[int, Clip],
    pairs: Sequence[Pair],
    runs: dict[int, ComboRun],
    learned: LearnedNames | None = None,
) -> list[tuple[ComboRun, float, float]]:
    """Each segment of a part with the combos it shows, on the timeline they were measured
    on: a camera file's segment takes the score of the goggle recording it shows."""
    parts = []
    for segment in segments:
        pair = next(
            (
                p
                for p in pairs
                if p.camera == clip.index
                and p.alignment.offset <= segment.start
                and segment.end <= p.alignment.offset + clips[p.goggle].analysed_duration
            ),
            None,
        )
        measured = clips[pair.goggle] if pair is not None else clip
        shift = pair.alignment.offset if pair is not None else 0.0
        if measured.cuts is None:
            continue
        if measured.index not in runs:
            cuts = measured.cuts
            runs[measured.index] = score_combos(cuts.signals, cuts.usable, learned=learned)
        parts.append((runs[measured.index], segment.start - shift, segment.end - shift))
    return parts


def render_montage(
    tools: Tools,
    clips: Sequence[Clip],
    shots: Sequence[Shot],
    final: Path,
    *,
    force: bool,
    encode: EncodeConfig,
    progress: Progress | None = None,
    music: Sequence[AudioFile] = (),
    vertical: bool = False,
    score_overlay: bool = False,
    pairs: Sequence[Pair] = (),
    sounds: Sequence[Path] = (),
    learned: LearnedNames | None = None,
) -> float:
    """Render ``shots`` in the order given to ``final`` and validate it; returns its duration.

        ``music`` tracks play one after another as the soundtrack, in place of the
        recordings' own sound (kept otherwise). ``vertical`` makes a 9:16 video for phones
        (`montage_fit`). ``score_overlay`` draws each recording's combo score over its shots
        (`combo.py`, `overlay.py`). Shots of a goggle recording in ``pairs`` are rendered from
        its camera file (`shown_from_camera`). With the score drawn, each trick also lands with
        its step of ``sounds`` (`streak.py`) over the recordings' sound. The score's trick names
    follow what the pilot taught (``learned``, `learned.py`)."""
    if not shots:
        raise InvalidInputError("no shots to render")
    scored = {clip.index: clip for clip in clips}  # whose measurements give the score
    runs: dict[int, ComboRun] = {}
    canvases: dict[int, OverlayConfig] = {}
    shots = shown_from_camera(clips, shots, pairs)
    fit = montage_fit(clips, shots, vertical=vertical)
    parts = montage_parts(clips, shots)
    sizes = [_fitted_frames(clip, segments, fit) for clip, segments in parts]
    frames = sum(sizes)
    temporary = temporary_output(final)
    try:
        with tempfile.TemporaryDirectory(prefix="fpvedit-", ignore_cleanup_errors=True) as work:
            work_dir = Path(work)
            files: list[Path] = []
            parts_sound: list[Path] = []
            for number, (clip, segments) in enumerate(parts):
                text = f"Rendering part {number + 1} of {len(parts)} ({clip.info.path.name})"
                part = work_dir / f"part{number:03d}.mp4"
                sound = None if music else work_dir / f"part{number:03d}.wav"
                drawn = None
                pieces = without_gaps(segments, clip.times, output_rate(clip.info)) or segments
                shown: list[tuple[ComboRun, float, float]] = []
                if score_overlay:
                    script = work_dir / f"part{number:03d}.ass"
                    shown = _scored_parts(clip, pieces, scored, pairs, runs, learned)
                    if clip.index not in canvases:
                        whole = overlay_canvas(tools, clip.info)
                        canvases[clip.index] = filled(whole) if fit.fill else whole
                    canvas = canvases[clip.index]
                    script.write_text(
                        ass_for_parts(shown, total=False, config=canvas), encoding="utf-8"
                    )
                    drawn = ass_filter(script)
                render(
                    tools,
                    clip.info,
                    pieces,
                    part,
                    encode=encode,
                    work_dir=work_dir,
                    fit=fit,
                    on_frames=_frame_progress(progress, text, sum(sizes[:number]), frames),
                    sound=sound,
                    length=sizes[number] / float(fit.rate),
                    overlay=drawn,
                )
                files.append(part)
                if sound is not None:
                    cues = cue_times(shown, len(sounds))
                    mixed = work_dir / f"part{number:03d}.cues.wav"
                    parts_sound.append(mix_cues(tools, sound, cues, sounds, mixed))
            if progress is not None:
                progress("Joining and checking the montage", 1.0)
            if music:
                video = work_dir / "video.mp4"
                join_parts(tools, files, video, work_dir)
                if progress is not None:
                    progress("Adding the music", 1.0)
                # Muxed on the local temporary disk, then copied: the montage's own folder
                # may be a FAT32 memory card (the DVR's), where FFmpeg's MP4 muxer failed
                # with "Invalid argument" while muxing the soundtrack.
                with_music = work_dir / "montage.mp4"
                add_music(tools, video, music, with_music, frames / float(fit.rate))
                shutil.copyfile(with_music, temporary)
            else:
                join_parts(tools, files, temporary, work_dir, parts_sound)
        validate_output(
            tools,
            temporary,
            expected_duration=frames / float(fit.rate),
            rate=fit.rate,
            expected_frames=frames,
            segments=len(shots),
            music=bool(music),
        )
        if progress is not None:
            progress("Checked", 1.0)  # last chance to cancel before the file appears
        finalize_output(temporary, final, force=force)
    finally:
        temporary.unlink(missing_ok=True)
    return frames / float(fit.rate)


def _frame_progress(
    progress: Progress | None, text: str, done: int, total: int
) -> Callable[[int], None] | None:
    if progress is None:
        return None
    report = progress
    report(text, done / max(1, total))
    return lambda frames: report(text, min(1.0, (done + frames) / max(1, total)))


VERTICAL_SIZE = (1080, 1920)


def montage_fit(clips: Sequence[Clip], shots: Sequence[Shot], *, vertical: bool = False) -> Fit:
    """The largest frame size of the clips the shots use (even, square pixels), so no clip
    loses detail, at the frame rate of the clip that fills most of the montage.

    ``vertical``: the 1080x1920 frame phone platforms expect, filled edge to edge with the
    middle of each picture, instead of the clips' own shape."""
    used = {shot.clip for shot in shots}
    clips = [clip for clip in clips if clip.index in used]
    share: dict[int, float] = {}
    for shot in shots:
        share[shot.clip] = share.get(shot.clip, 0.0) + shot.duration
    main = max(clips, key=lambda clip: (share.get(clip.index, 0.0), -clip.index))
    width, height = max((_display_size(clip.info) for clip in clips), key=lambda s: s[0] * s[1])
    if vertical:
        return Fit(*VERTICAL_SIZE, output_rate(main.info), fill=True)
    return Fit(width - width % 2, height - height % 2, output_rate(main.info))


def _display_size(info: MediaInfo) -> tuple[int, int]:
    width, height = decoded_size(info)
    aspect = float(info.video.sample_aspect_ratio) or 1.0
    if info.video.rotation % 180 == 90:
        return width, round(height * aspect)
    return round(width * aspect), height


def overlay_canvas(tools: Tools, info: MediaInfo) -> OverlayConfig:
    """The score overlay's canvas for ``info``: the frame's shape, with the picture found
    inside any black bars, so nothing is drawn on the bars, and the OSD items found on
    the picture, so the score is drawn where it covers none of them."""
    full = decoded_size(info)
    shown = sample_size(info)
    samples = sample_frames(tools, info)
    sample_area = detect_active_area(samples, shown)
    canvas = dataclasses.replace(
        canvas_for(*_display_size(info)), osd=osd_items(samples, sample_area)
    )
    area = scale_area(sample_area, shown, full)
    if (area.width, area.height) == full:
        return canvas
    sx, sy = canvas.width / full[0], canvas.height / full[1]
    box = (round(area.x * sx), round(area.y * sy), round(area.width * sx), round(area.height * sy))
    return dataclasses.replace(canvas, area=box)


def _fitted_frames(clip: Clip, segments: Sequence[Interval], fit: Fit) -> int:
    rate = output_rate(clip.info)
    frames = expected_frame_count(segments, rate, clip.times)
    if rate == fit.rate:
        return frames
    # The render renumbers the kept frames without gaps, then converts the rate; FFmpeg
    # shows a last half frame as a whole one.
    return math.floor(frames * fit.rate / rate + 0.5)


def montage_document(
    infos: Sequence[MediaInfo],
    clips: Sequence[Clip],
    shots: Sequence[Shot],
    fit: Fit,
    config: MontageConfig,
    warnings: Sequence[str],
) -> dict[str, Any]:
    """JSON-ready description of a montage: the clips, and the shots in playing order."""
    usable = {clip.index for clip in clips}
    measured = {
        clip.index: clip.cuts.signals.attitude.to_json()
        for clip in clips
        if clip.cuts is not None and clip.cuts.signals.attitude is not None
    }
    kinds = {clip.index: clip.source for clip in clips if clip.source is not None}
    return {
        "fpvedit_version": __version__,
        "config": dataclasses.asdict(config),
        "output": {"width": fit.width, "height": fit.height, "fps": str(fit.rate)},
        "clips": [
            {
                "path": str(info.path),
                "duration": info.duration,
                "usable": index in usable,
                **(
                    {"source": {"kind": kinds[index].kind.label, "reason": kinds[index].reason}}
                    if index in kinds
                    else {}
                ),
                **({"turns": measured[index]} if index in measured else {}),
            }
            for index, info in enumerate(infos)
        ],
        "shots": [
            {
                "clip": shot.clip,
                "source": infos[shot.clip].path.name,
                "start": round(shot.start, 3),
                "end": round(shot.end, 3),
                "score": round(shot.score, 2),
                "moments": [
                    {"time": round(m.time, 2), "kind": m.kind.value, "trick": m.name}
                    for m in shot.moments
                ],
            }
            for shot in shots
        ],
        "warnings": list(warnings),
    }


def render_trim(
    tools: Tools,
    info: MediaInfo,
    segments: tuple[Interval, ...],
    final: Path,
    *,
    force: bool,
    config: PipelineConfig,
    times: NDArray[np.float64] | None = None,
    encode: EncodeConfig | None = None,
    draw: Callable[[list[tuple[float, float]]], str] | None = None,
    on_frames: Callable[[int], None] | None = None,
    fit: Fit | None = None,
    cues: Callable[[list[tuple[float, float]]], list[tuple[float, int]]] | None = None,
    sounds: Sequence[Path] = (),
) -> None:
    """Render ``segments`` of one recording, with its sound, to ``final`` and validate it.

    ``draw`` makes an overlay script (`overlay.ass_for_segments`) for the segments, drawn
    over the picture. ``fit`` reshapes the picture (at the recording's own frame rate).
    ``cues`` gives the times and steps of ``sounds`` mixed over the sound (`streak.py`)."""
    if fit is not None and fit.rate != output_rate(info):
        raise ValueError("a trim keeps the recording's own frame rate")
    rate = output_rate(info)
    frames = expected_frame_count(segments, rate, times)
    temporary = temporary_output(final)
    try:
        with tempfile.TemporaryDirectory(prefix="fpvedit-", ignore_cleanup_errors=True) as work:
            work_dir = Path(work)
            picture, sound = work_dir / "edit.mp4", work_dir / "edit.wav"
            drawn = None
            pieces = without_gaps(segments, times, rate) or segments
            spans = [(piece.start, piece.end) for piece in pieces]
            if draw is not None:
                script = work_dir / "edit.ass"
                script.write_text(draw(spans), encoding="utf-8")
                drawn = ass_filter(script)
            render(
                tools,
                info,
                pieces,
                picture,
                encode=encode or config.encode,
                work_dir=work_dir,
                sound=sound,
                length=frames / float(rate),
                overlay=drawn,
                on_frames=on_frames,
                fit=fit,
            )
            if cues is not None and sounds:
                sound = mix_cues(tools, sound, cues(spans), sounds, work_dir / "cues.wav")
            join_parts(tools, [picture], temporary, work_dir, [sound])
        validate_output(
            tools,
            temporary,
            expected_duration=frames / float(rate),
            rate=rate,
            expected_frames=frames,
            segments=len(segments),
        )
        finalize_output(temporary, final, force=force)
    finally:
        temporary.unlink(missing_ok=True)


def _gap_warnings(info: MediaInfo, times: NDArray[np.float64] | None) -> list[str]:
    """Mention missing frames (signal loss): the edit plays straight across them."""
    if times is None or info.video.nominal_rate is None:
        return []
    gaps = frame_gaps(times, info.video.nominal_rate)
    if not gaps:
        return []
    start, longest = max(gaps, key=lambda gap: gap[1])
    return [
        f"{info.path.name} has {len(gaps)} gap(s) with missing frames (longest {longest:.2f} s "
        f"at {start:.1f} s, e.g. video signal loss); the edit skips over them"
    ]


def _write_analysis(path: Path, analysis: Analysis, tools: Tools, config: PipelineConfig) -> None:
    document = analysis_document(analysis, tools, config.analysis)
    document["config"]["encode"] = {
        "video_codec": config.encode.video_codec,
        "preset": config.encode.preset,
        "crf": config.encode.crf,
    }
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")


def render_replay(
    tools: Tools,
    source: Path,
    scores: ComboRun,
    final: Path,
    *,
    force: bool,
    encode: EncodeConfig,
    progress: Progress | None = None,
    sounds: Sequence[Path] = (),
) -> float:
    """The whole recording with its combo score drawn over it, to ``final``; returns its
    duration. Each trick lands with its step of ``sounds`` (`streak.py`). The recording
    itself is only read."""
    info = probe(tools, source)
    times = frame_times(tools, info)
    end = _recording_end(info, times)
    canvas = overlay_canvas(tools, info)
    return _render_scored(
        tools,
        info,
        times,
        (0.0, end),
        final,
        lambda spans: ass_for_segments(scores, spans, config=canvas),
        force=force,
        encode=encode,
        progress=progress,
        text=f"Making the replay of {source.name}",
        cues=lambda spans: cue_times([(scores, *span) for span in spans], len(sounds)),
        sounds=sounds,
    )


SCORE_CLIP_S = (15.0, 30.0)  # shortest and longest score clip
SCORE_CLIP_AFTER_S = 2.5  # kept after the combo's last trick, for its rating word


def score_clip_span(combo: Combo, length: float) -> tuple[float, float]:
    """The part of a recording ``length`` seconds long that its score clip shows: the
    combo with its rating word, and lead-in up to the shortest clip, at most the longest
    (then the combo's end is kept)."""
    shortest, longest = SCORE_CLIP_S
    start, end = combo.start - 2.0, min(length, combo.end + SCORE_CLIP_AFTER_S)
    if end - start < shortest:
        extra = shortest - (end - start)
        start -= extra * 0.75
        end = min(length, end + extra * 0.25)
    start = max(0.0, max(start, end - longest))
    end = min(length, max(end, start + min(shortest, length)))
    return start, end


def render_score_clip(
    tools: Tools,
    source: Path,
    scores: ComboRun,
    final: Path,
    *,
    force: bool,
    encode: EncodeConfig,
    progress: Progress | None = None,
    sounds: Sequence[Path] = (),
) -> float:
    """A vertical 1080x1920 video of the flight's best combo with its score drawn over it,
    and its tricks' steps of ``sounds``, to post; returns its length. The recording itself
    is only read."""
    best = scores.best
    if best is None:
        raise InvalidInputError(f"{source.name} has no combo to show")
    info = probe(tools, source)
    times = frame_times(tools, info)
    span = score_clip_span(best, _recording_end(info, times))
    run = ComboRun(scores.version, (best,))
    canvas = filled(overlay_canvas(tools, info))
    return _render_scored(
        tools,
        info,
        times,
        span,
        final,
        lambda spans: ass_for_segments(run, spans, total=False, config=canvas),
        force=force,
        encode=encode,
        progress=progress,
        text=f"Making the score clip of {source.name}",
        fit=Fit(*VERTICAL_SIZE, output_rate(info), fill=True),
        cues=lambda spans: cue_times([(run, *span) for span in spans], len(sounds)),
        sounds=sounds,
    )


def _recording_end(info: MediaInfo, times: NDArray[np.float64] | None) -> float:
    """Where the recording's last frame ends, on the analysis timeline."""
    if times is not None and len(times):
        return float(times[-1]) + 1.0 / float(output_rate(info))
    return info.duration or 0.0


def _render_scored(
    tools: Tools,
    info: MediaInfo,
    times: NDArray[np.float64] | None,
    span: tuple[float, float],
    final: Path,
    draw: Callable[[list[tuple[float, float]]], str],
    *,
    force: bool,
    encode: EncodeConfig,
    progress: Progress | None,
    text: str,
    fit: Fit | None = None,
    cues: Callable[[list[tuple[float, float]]], list[tuple[float, int]]] | None = None,
    sounds: Sequence[Path] = (),
) -> float:
    if span[1] - span[0] <= 0:
        raise InvalidInputError(f"{info.path.name} has no frames to show")
    rate = output_rate(info)
    segments = tuple(snap_to_frames([Interval(*span)], rate))
    frames = expected_frame_count(segments, rate, times)
    render_trim(
        tools,
        info,
        segments,
        final,
        force=force,
        config=PipelineConfig(),
        times=times,
        encode=encode,
        draw=draw,
        on_frames=_frame_progress(progress, text, 0, frames),
        fit=fit,
        cues=cues,
        sounds=sounds,
    )
    return frames / float(rate)
