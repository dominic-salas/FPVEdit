"""Render selected intervals to an H.264 + AAC MP4, validate it, then move it into place.

The recording's own sound is kept, cut exactly where the picture is: the same intervals
are selected from it on the same timeline (`build_audio_graph`), in a pass of its own so
the picture's encode is the same with or without it. Each part's sound is written as
PCM exactly as long as its picture; `join_parts` joins the parts' sound sample for
sample and encodes it to AAC once, so sound and picture stay together however many
parts there are (AAC per part would shift each joined part by the encoder's delay). A
recording without audio gives silence. Music, when added, replaces it (`add_music`).

The source is decoded once and a ``select`` filter keeps the frames inside the
intervals, so memory use does not grow with the number of cuts (separate trim chains
per segment made FFmpeg 6 buffer gigabytes). Frames get new
timestamps at the source's own frame rate, which keeps the rate identical on FFmpeg 6,
7 and 9 (FFmpeg 7's concat defaulted to 25 fps). Cuts are frame-accurate; stream copy
is not used because H.264 can only be cut cleanly at keyframes.

Output is standard limited-range BT.709 H.264, whatever range the source used (analog
DVRs often record full-range "yuvj" video), so every player shows the same levels.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fpvedit.errors import (
    EncodeError,
    InvalidInputError,
    MediaToolError,
    OutputExistsError,
    OutputLocationError,
    ToolNotFoundError,
    ValidationError,
)
from fpvedit.highlights import Interval
from fpvedit.media import (
    AudioFile,
    MediaInfo,
    Tools,
    frame_gaps,
    output_rate,
    probe,
    run_tool,
    run_tool_with_progress,
)

OUTPUT_SUFFIX = "_highlight"
# A boundary belongs to the frame nearest to it: frames are selected from half a frame
# before each boundary, which absorbs timestamp rounding (1 ms timebases in MKV/MP4).
BOUNDARY_FRAMES = 0.5
READ_MARGIN_S = 2.0  # decoding stops this long after the last kept frame
RENDER_ACTION = "encoding the video"
# A part whose first kept frame is this far into its clip seeks instead of decoding the
# clip from the start; decoding then begins at the keyframe before SEEK_LEAD_S earlier.
SEEK_AFTER_S = 10.0
SEEK_LEAD_S = 5.0
KEYFRAME_MARGIN_S = 10.0  # extra reading after a seek, for a keyframe far before it


@dataclass(frozen=True)
class EncodeConfig:
    video_codec: str = "libx264"
    preset: str = "medium"
    crf: int = 18  # constant quality; for NVENC its -cq level

    def codec_args(self, rate: Fraction = Fraction(30)) -> list[str]:
        """Constant quality in the structure YouTube asks for: High profile, 2 B-frames and
        a closed GOP of half the frame rate at ``rate``."""
        structure = ["-profile:v", "high", "-bf", "2", "-g", str(max(1, round(rate / 2)))]
        if self.video_codec == "h264_nvenc":
            # Constant-quality VBR, the closest NVENC match to x264's CRF.
            return [
                *("-c:v", "h264_nvenc", "-preset", self.preset, "-tune", "hq"),
                *("-rc", "vbr", "-cq", str(self.crf), "-b:v", "0"),
                *structure,
            ]
        return [
            *("-c:v", self.video_codec, "-preset", self.preset, "-crf", str(self.crf)),
            *structure,
        ]


# NVIDIA GPU encoding: much faster than libx264 at a similar look for this footage.
NVENC = EncodeConfig(video_codec="h264_nvenc", preset="p5", crf=19)


DEVICES = ("auto", "cpu", "cuda")


def encoders(tools: Tools, device: str, cpu: EncodeConfig) -> list[EncodeConfig]:
    """Encoders to try in order: ``auto`` is NVENC when it works here, then ``cpu``;
    ``cuda`` is NVENC only and fails if it is unavailable."""
    if device not in DEVICES:
        raise InvalidInputError(f"device must be one of {', '.join(DEVICES)}, not {device!r}")
    if device == "cpu":
        return [cpu]
    if nvenc_works(tools):
        return [NVENC] if device == "cuda" else [NVENC, cpu]
    if device == "cuda":
        raise ToolNotFoundError(
            "--device cuda: this FFmpeg cannot encode on an NVIDIA GPU (h264_nvenc) here; "
            "check the NVIDIA driver, or use --device cpu"
        )
    return [cpu]


def with_fallback[Result](
    choices: Sequence[EncodeConfig], attempt: Callable[[EncodeConfig], Result]
) -> tuple[Result, EncodeConfig]:
    """``attempt(encode)`` with each encoder in turn until one works; only a failed encode
    moves on to the next (other failures are real problems and are raised)."""
    for number, encode in enumerate(choices):
        try:
            return attempt(encode), encode
        except EncodeError:
            if number == len(choices) - 1:
                raise
    raise ValueError("no encoder to try")


def nvenc_works(tools: Tools) -> bool:
    """True if this FFmpeg build can encode H.264 on an NVIDIA GPU here (a tiny test encode)."""
    args = [
        *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error"),
        *("-f", "lavfi", "-i", "color=black:size=256x144:rate=30", "-frames:v", "5"),
        *NVENC.codec_args(),
        *("-f", "null", "-"),
    ]
    try:
        run_tool(args, action="testing NVENC")
    except (MediaToolError, ToolNotFoundError):
        return False
    return True


def default_output_path(source: Path, suffix: str = OUTPUT_SUFFIX) -> Path:
    """`<stem>_highlight.mp4` beside the source, or `_highlight-2` etc. if taken."""
    first = source.with_name(f"{source.stem}{suffix}.mp4")
    if not first.exists():
        return first
    for index in range(2, 1000):
        candidate = source.with_name(f"{source.stem}{suffix}-{index}.mp4")
        if not candidate.exists():
            return candidate
    raise OutputExistsError(f"too many existing outputs next to {source.name}; use --output")


def resolve_output_path(
    source: Path | Sequence[Path],
    requested: Path | None,
    force: bool,
    suffix: str = OUTPUT_SUFFIX,
) -> Path:
    sources = [source] if isinstance(source, Path) else list(source)
    output = (requested or default_output_path(sources[0], suffix)).resolve()
    if any(_same_file(output, path) for path in sources):
        raise InvalidInputError("the output path is the same as an input; refusing to overwrite it")
    if output.suffix.lower() != ".mp4":
        raise InvalidInputError(f"output must be an .mp4 file: {output}")
    if output.exists() and not force:
        raise OutputExistsError(f"{output} already exists; use --force to replace it")
    if output.exists() and not output.is_file():
        raise InvalidInputError(f"output path exists and is not a file: {output}")
    if not output.parent.is_dir():
        raise InvalidInputError(f"output folder does not exist: {output.parent}")
    return output


def _same_file(a: Path, b: Path) -> bool:
    """True if both paths name one file, including on case-insensitive filesystems."""
    if a.exists() and b.exists():
        return a.samefile(b)
    return os.path.normcase(a) == os.path.normcase(b.resolve())


def snap_to_frames(intervals: Sequence[Interval], rate: Fraction) -> tuple[Interval, ...]:
    """Move each boundary to the nearest frame time.

    The edit's duration and frame count are then exact, which validation relies on.
    """
    snapped = []
    for interval in intervals:
        start = _next_frame(interval.start, rate)
        end = _next_frame(interval.end, rate)
        if end > start:
            snapped.append(Interval(float(start), float(end)))
    return tuple(snapped)


def _next_frame(seconds: float, rate: Fraction) -> Fraction:
    index = math.ceil(seconds * float(rate) - BOUNDARY_FRAMES)
    return Fraction(max(0, index)) / rate


def without_gaps(
    intervals: Sequence[Interval], times: NDArray[np.float64] | None, rate: Fraction
) -> tuple[Interval, ...]:
    """``intervals`` split around stretches with missing frames (signal loss).

    The picture plays straight across such a gap (`build_filter_graph` renumbers the
    frames), so the sound and the overlay must leave it out too or they fall behind by
    its length. Each piece before a gap keeps its last frame for one frame's time; the
    frames kept are the same as the unsplit intervals'.
    """
    if times is None:
        return tuple(intervals)
    frame = 1 / float(rate)
    gaps = [(start + frame, start + length) for start, length in frame_gaps(times, rate)]
    pieces: list[Interval] = []
    for interval in intervals:
        start = interval.start
        for gap_start, gap_end in gaps:
            if gap_end <= start or gap_start >= interval.end:
                continue
            if gap_start > start:
                pieces.append(Interval(start, gap_start))
            start = max(start, gap_end)
        if interval.end > start:
            pieces.append(Interval(start, interval.end))
    return tuple(pieces)


def expected_frame_count(
    intervals: Sequence[Interval], rate: Fraction, times: NDArray[np.float64] | None = None
) -> int:
    """Frames the render keeps from frame-snapped ``intervals``.

    With the source's frame ``times`` (`media.frame_times`) the frames are counted the way
    the render selects them, so gaps from signal loss are allowed for. Without them the
    source is assumed to be perfectly constant-rate.
    """
    if times is None:
        return sum(
            round(Fraction(i.end) * rate) - round(Fraction(i.start) * rate) for i in intervals
        )
    margin = BOUNDARY_FRAMES / float(rate)
    return sum(
        int(np.searchsorted(times, i.end - margin) - np.searchsorted(times, i.start - margin))
        for i in intervals
    )


@dataclass(frozen=True)
class Fit:
    """Output frame size and rate for a montage of clips that may differ in both."""

    width: int
    height: int
    rate: Fraction
    # Fill the frame (cut off what sticks out, e.g. the sides of a landscape clip in a
    # vertical 9:16 frame) instead of fitting it whole on black.
    fill: bool = False


def build_filter_graph(
    intervals: Sequence[Interval],
    *,
    video_index: int,
    rate: Fraction,
    fit: Fit | None = None,
    origin: float | None = None,
    overlay: str | None = None,
) -> str:
    """Filter graph that keeps ``intervals`` of input 0 as one continuous ``[v]``.

    Interval times are on the analysis timeline (seconds since the first video frame)
    and should already be snapped to frame times (`snap_to_frames`). With ``fit`` the
    frames are converted to its rate and scaled to fit its size, centred on black (with
    ``fit.fill``: scaled to fill it, the middle kept).
    ``origin`` is the first frame's timestamp in seconds, for input that was seeked with
    ``-copyts`` (its first frame is then not the recording's).
    ``overlay`` is a filter that draws on the frames (`overlay.ass_filter`): on the
    recording's own picture, with square pixels, before it is scaled to ``fit`` (so the
    text stays inside the picture and is no sharper than it), or on the finished frames
    when ``fit.fill`` crops the picture.
    """
    if not intervals:
        raise ValueError("at least one interval is required")
    margin = BOUNDARY_FRAMES / float(rate)
    keep = "+".join(f"between(t,{i.start - margin:.6f},{i.end - margin:.6f})" for i in intervals)
    drawn = f"{overlay}," if overlay else ""
    early = fit is not None and not fit.fill
    if fit is None:
        # yuv420p H.264 needs even dimensions; uses the post-rotation size, so it is
        # safe for footage with rotation metadata.
        crop = "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"
    else:
        crop = (
            "scale=trunc(iw*sar/2)*2:ih,setsar=1,"  # square pixels first
            f"fps={fit.rate.numerator}/{fit.rate.denominator},"
            + (drawn if early else "")
            + (
                f"scale={fit.width}:{fit.height}:force_original_aspect_ratio=increase:"
                "flags=lanczos,"
                f"crop={fit.width}:{fit.height},setsar=1"
                if fit.fill
                else f"scale={fit.width}:{fit.height}:force_original_aspect_ratio=decrease,"
                f"pad={fit.width}:{fit.height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
            )
        )
    colour = (
        "scale=in_range=auto:out_range=tv:in_color_matrix=auto:out_color_matrix=bt709,"
        "format=yuv420p"
    )
    # setpts renumbers the frames but keeps each one's duration: the frame before a
    # signal-loss gap would still last ~1 s and the constant-rate encoder would repeat
    # it. The fps filter resets every duration to one frame.
    retime = (
        f"setpts=N*{rate.denominator}/{rate.numerator}/TB,fps={rate.numerator}/{rate.denominator}"
    )
    start = "PTS-STARTPTS" if origin is None else f"PTS-{origin:.6f}/TB"
    late = "" if early else drawn
    return f"[0:{video_index}]setpts={start},select='{keep}',{retime},{crop},{late}{colour}[v]"


AUDIO_RATE = 48000
AUDIO_BITRATE = "384k"  # YouTube's recommendation for stereo
LOUDNESS_TARGET = -14.0  # LUFS: YouTube only turns louder sound down, never quieter up
PEAK_CEILING = -1.0  # dBTP
MAX_BOOST = 12.0  # dB: a nearly silent recording stays quiet instead of becoming hiss


def loudness_gain(integrated: float, peak: float) -> float:
    """The one gain (dB) that brings sound to the target without its peaks passing the
    ceiling. One gain keeps the sound's own dynamics. Silence (not finite) is left alone."""
    if not (math.isfinite(integrated) and math.isfinite(peak)):
        return 0.0
    return min(LOUDNESS_TARGET - integrated, PEAK_CEILING - peak, MAX_BOOST)


def measured_gain(tools: Tools, inputs: Sequence[str], graph: str) -> float:
    """`loudness_gain` of the sound ``graph`` makes from ``inputs``; ``graph`` ends in
    ``[sound]``, and nothing else is written."""
    result = run_tool(
        [
            *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "info"),
            *inputs,
            *("-filter_complex", f"{graph};[sound]loudnorm=print_format=json[measured]"),
            *("-map", "[measured]", "-f", "null", "-"),
        ],
        action="measuring the loudness",
    )
    found = dict(re.findall(r'"(input_i|input_tp)"\s*:\s*"([^"]+)"', result.stderr))
    return loudness_gain(float(found["input_i"]), float(found["input_tp"]))


def build_audio_graph(
    intervals: Sequence[Interval],
    *,
    audio_index: int | None,
    start: float,
    length: float,
) -> str:
    """Filter graph that keeps ``intervals`` of input 0's audio as one continuous ``[a]``,
    on the same timeline as `build_filter_graph`'s picture, exactly ``length`` seconds.

    ``start`` is the timestamp (seconds, as the input is read) of the first video frame,
    where that timeline starts: a recording's audio may start before or after its
    picture. Silence pads it to ``length``; without ``audio_index`` it is all silence.
    """
    if not intervals:
        raise ValueError("at least one interval is required")
    layout = f"aformat=sample_fmts=s16:sample_rates={AUDIO_RATE}:channel_layouts=stereo"
    samples = round(length * AUDIO_RATE)
    if audio_index is None:
        return f"anullsrc=r={AUDIO_RATE}:cl=stereo,atrim=end_sample={samples},{layout}[a]"
    # atrim cuts to the sample (aselect keeps whole audio frames, up to 21 ms off per cut).
    count = len(intervals)
    pieces = "".join(f"[s{k}]" for k in range(count))
    cuts = ";".join(
        f"[s{k}]atrim=start={i.start:.6f}:end={i.end:.6f},asetpts=PTS-STARTPTS[c{k}]"
        for k, i in enumerate(intervals)
    )
    joined = "".join(f"[c{k}]" for k in range(count))
    # Resampled only after the cuts: resampling first shifted the sound by ~0.1 s.
    return (
        f"[0:{audio_index}]asetpts=PTS-{start:.6f}/TB,asplit={count}{pieces};{cuts};"
        f"{joined}concat=n={count}:v=0:a=1,aresample={AUDIO_RATE},{layout},"
        f"apad,atrim=end_sample={samples}[a]"
    )


def render(
    tools: Tools,
    info: MediaInfo,
    intervals: Sequence[Interval],
    destination: Path,
    *,
    encode: EncodeConfig,
    work_dir: Path,
    fit: Fit | None = None,
    on_frames: Callable[[int], None] | None = None,
    seek: bool = True,
    sound: Path | None = None,
    length: float | None = None,
    overlay: str | None = None,
) -> None:
    """Encode frame-snapped ``intervals`` to ``destination`` (picture only), a temporary
    path the caller owns; with ``sound``, also write their sound there as PCM WAV,
    ``length`` seconds long (the picture's: frames / output rate; by default the
    intervals' total), for `join_parts`.

    ``on_frames`` is called with the number of frames written so far; if it raises, the
    encode stops. With ``seek``, intervals late in the recording are reached by seeking
    instead of decoding everything before them; the frames kept are the same.
    ``overlay`` is drawn on the frames (`build_filter_graph`).
    """
    rate = output_rate(info)
    first, last = min(i.start for i in intervals), max(i.end for i in intervals)
    origin = first_frame_time(tools, info) if seek and first > SEEK_AFTER_S else None
    graph = build_filter_graph(
        intervals,
        video_index=info.video.index,
        rate=rate,
        fit=fit,
        origin=origin,
        overlay=overlay,
    )
    script = work_dir / f"{destination.stem}.filter_graph.txt"
    script.write_text(graph, encoding="utf-8")
    out_rate = fit.rate if fit is not None else rate
    # Stop reading a little after the last kept frame instead of decoding the whole file.
    # Input times count from the start of the file, analysis times from the first frame.
    video_start = origin if origin is not None else _video_start(info)
    offset = video_start - info.start_time
    if origin is None:
        reading = ["-t", f"{last + READ_MARGIN_S + max(0.0, offset):.3f}"]
    else:
        # Keep the file's timestamps (the graph subtracts ``origin``) and start decoding at
        # the keyframe before the seek point; ``select`` drops the frames before ``first``.
        begin = first - SEEK_LEAD_S
        span = last - begin + READ_MARGIN_S + KEYFRAME_MARGIN_S
        reading = [
            *("-copyts", "-noaccurate_seek"),
            *("-ss", f"{begin + offset:.3f}", "-t", f"{span:.3f}"),
        ]
    args = [
        tools.ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-y",
        *reading,
        "-i",
        str(info.path),
        tools.filter_script_option,
        str(script),
        "-map",
        "[v]",
        "-r",
        f"{out_rate.numerator}/{out_rate.denominator}",
        *encode.codec_args(out_rate),
        "-pix_fmt",
        "yuv420p",
        *("-color_range", "tv", "-colorspace", "bt709"),
        *("-color_primaries", "bt709", "-color_trc", "bt709"),
        *("-an", "-sn", "-dn"),
        *("-movflags", "+faststart", "-f", "mp4", str(destination)),
    ]
    try:
        if on_frames is None:
            run_tool(args, action=RENDER_ACTION)
        else:
            run_tool_with_progress(args, action=RENDER_ACTION, on_frames=on_frames)
        if sound is not None:
            # Read with the file's own timestamps: without -copyts FFmpeg starts the audio
            # at 0 on its own and loses how far it is from the picture. The timeline starts
            # at the first frame (``origin`` when seeking, else the picture's first time).
            graph = build_audio_graph(
                intervals,
                audio_index=info.audio.index if info.audio is not None else None,
                start=video_start,
                length=length if length is not None else sum(i.end - i.start for i in intervals),
            )
            audio_script = work_dir / f"{destination.stem}.audio_graph.txt"
            audio_script.write_text(graph, encoding="utf-8")
            copyts = () if origin is not None else ("-copyts",)  # seeking reads with it
            source = (
                (*copyts, *reading, "-vn", "-i", str(info.path)) if info.audio is not None else ()
            )
            run_tool(
                [
                    *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y", *source),
                    *(tools.filter_script_option, str(audio_script), "-map", "[a]"),
                    *("-c:a", "pcm_s16le", "-f", "wav", str(sound)),
                ],
                action=RENDER_ACTION,
            )
    except EncodeError:
        raise
    except MediaToolError as exc:
        raise EncodeError(exc.action, exc.returncode, exc.stderr) from exc


def _video_start(info: MediaInfo) -> float:
    return info.video.start_time if info.video.start_time is not None else info.start_time


def first_frame_time(tools: Tools, info: MediaInfo) -> float | None:
    """Timestamp (s) of the first frame the decoder outputs, where the render's and the
    analysis's timeline starts; None if it cannot be read."""
    args = [
        *(tools.ffprobe, "-v", "error", "-select_streams", str(info.video.index)),
        *("-read_intervals", "%+#120", "-show_entries", "frame=best_effort_timestamp_time"),
        *("-of", "csv=p=0", "-i", str(info.path)),
    ]
    try:
        output = run_tool(args, action=f"reading the first frame of {info.path.name}").stdout
    except MediaToolError:
        return None
    for line in output.split():
        try:
            return float(line.strip().strip(","))
        except ValueError:
            continue
    return None


def join_parts(
    tools: Tools,
    parts: Sequence[Path],
    destination: Path,
    work_dir: Path,
    sounds: Sequence[Path] = (),
) -> None:
    """Join rendered parts (same codec, size and rate) without encoding them again; with
    ``sounds`` (each part's, from `render`), their sound joined sample for sample and
    encoded to AAC once becomes the audio track."""
    if not parts:
        raise ValueError("at least one part is required")
    if sounds and len(sounds) != len(parts):
        raise ValueError("one sound per part is required")

    def listing(name: str, files: Sequence[Path]) -> Path:
        # Paths in the list are relative to it; the files are named by us: no quoting.
        path = work_dir / name
        path.write_text(
            "".join(f"file '{file.relative_to(work_dir).as_posix()}'\n" for file in files),
            encoding="utf-8",
        )
        return path

    concat = ("-f", "concat", "-safe", "0", "-i")
    args = [
        *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y"),
        *concat,
        str(listing("parts.txt", parts)),
    ]
    if sounds:
        args += [*concat, str(listing("sounds.txt", sounds))]
        gain = measured_gain(tools, args[args.index("-y") + 1 :], "[1:a:0]anull[sound]")
        args += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", f"volume={gain:.2f}dB"]
        args += ["-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ar", str(AUDIO_RATE), "-ac", "2"]
    else:
        args += ["-map", "0:v:0", "-c", "copy", "-an"]
    args += ["-sn", "-dn", "-movflags", "+faststart", "-f", "mp4", str(destination)]
    run_tool(args, action="joining the montage")


def validate_output(
    tools: Tools,
    path: Path,
    *,
    expected_duration: float,
    rate: Fraction | None = None,
    expected_frames: int | None = None,
    segments: int = 1,
    music: bool = False,
    sound: bool = True,
) -> MediaInfo:
    """Check the streams, frame rate, frame count, colour range and duration, then decode
    it all. With ``music`` or ``sound`` the file must have one AAC audio track (the
    soundtrack or the recordings' sound); otherwise none.
    """
    try:
        info = probe(tools, path, count_frames=True)
    except InvalidInputError as exc:
        raise ValidationError(f"rendered file is not readable: {exc}") from exc
    video = info.video
    if video.codec != "h264":
        raise ValidationError(f"rendered video codec is {video.codec}, expected h264")
    if rate is not None and video.nominal_rate != rate:
        raise ValidationError(
            f"rendered frame rate is {video.nominal_rate} fps, expected {rate} fps"
        )
    if video.pix_fmt != "yuv420p" or video.color_range != "tv":
        raise ValidationError(
            f"rendered video is {video.pix_fmt} / {video.color_range} range, "
            "expected yuv420p limited (tv) range"
        )
    if (music or sound) and (info.audio is None or info.audio.codec != "aac"):
        what = "soundtrack" if music else "audio track (the recordings' sound)"
        raise ValidationError(f"rendered file has no AAC {what}")
    if not (music or sound) and info.audio is not None:
        raise ValidationError("rendered file has an audio track; expected video only")
    if expected_frames is not None and video.frame_count is not None:
        # Recordings with dropped frames have a few fewer frames than their timestamps
        # promise; a wrong output rate changes the count by far more.
        tolerance = max(2 * segments, round(0.01 * expected_frames))
        if abs(video.frame_count - expected_frames) > tolerance:
            raise ValidationError(
                f"rendered video has {video.frame_count} frames, expected about {expected_frames}"
            )
    if info.duration is None:
        raise ValidationError("rendered file has no duration")
    tolerance_s = max(0.5, 0.02 * expected_duration)
    if abs(info.duration - expected_duration) > tolerance_s:
        raise ValidationError(
            f"rendered duration {info.duration:.2f} s differs from the expected "
            f"{expected_duration:.2f} s"
        )
    decode = run_tool(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        action="decoding the rendered video",
    )
    if decode.stderr.strip():
        raise ValidationError(f"decoding the rendered video reported errors: {decode.stderr}")
    return info


MUSIC_FADE_S = 2.0  # a track cut by the end of the montage fades out over this time
MUSIC_RATE = 48000
MUSIC_BITRATE = AUDIO_BITRATE


def soundtrack_filter(
    tracks: Sequence[AudioFile], duration: float, gain: float = 0.0, label: str = "music"
) -> str:
    """Filter graph for inputs 1..n (the tracks): played one after another, cut to
    ``duration`` (faded out when cut), silence after the last track if they are short,
    ``gain`` dB louder, as ``[label]``."""
    if not tracks:
        raise ValueError("at least one track is required")
    chains = [
        f"[{i}:a:0]aresample={MUSIC_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo[t{i}]"
        for i in range(1, len(tracks) + 1)
    ]
    joined = "".join(f"[t{i}]" for i in range(1, len(tracks) + 1))
    chain = f"{joined}concat=n={len(tracks)}:v=0:a=1,apad,atrim=end={duration:.3f}"
    if sum(track.duration for track in tracks) > duration + 0.05:
        fade = min(MUSIC_FADE_S, duration / 2)
        chain += f",afade=t=out:st={duration - fade:.3f}:d={fade:.3f}"
    return ";".join([*chains, f"{chain},volume={gain:.2f}dB,asetpts=N/SR/TB[{label}]"])


def add_music(
    tools: Tools, video: Path, tracks: Sequence[AudioFile], destination: Path, duration: float
) -> None:
    """Write ``video`` (copied, not encoded again) with ``tracks`` as its soundtrack."""
    args = [tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(video)]
    for track in tracks:
        args += ["-i", str(track.path)]
    inputs = args[args.index("-y") + 1 :]
    gain = measured_gain(tools, inputs, soundtrack_filter(tracks, duration, label="sound"))
    args += [
        *("-filter_complex", soundtrack_filter(tracks, duration, gain)),
        *("-map", "0:v:0", "-map", "[music]", "-c:v", "copy"),
        *("-c:a", "aac", "-b:a", MUSIC_BITRATE, "-ar", str(MUSIC_RATE), "-ac", "2"),
        *("-t", f"{duration:.3f}", "-sn", "-dn"),
        *("-movflags", "+faststart", "-f", "mp4", str(destination)),
    ]
    run_tool(args, action="adding the music")


def temporary_output(final: Path) -> Path:
    """Reserve a unique temporary file next to the final output (same filesystem)."""
    try:
        handle, name = tempfile.mkstemp(
            prefix=f".{final.stem}.", suffix=".partial.mp4", dir=final.parent
        )
    except OSError as exc:
        raise OutputLocationError(
            f"cannot write the output in {final.parent}: {exc.strerror or exc}"
        ) from exc
    os.close(handle)
    return Path(name)


def finalize_output(temporary: Path, final: Path, *, force: bool) -> None:
    """Move the validated file into place; without ``force`` never replace anything."""
    if force:
        temporary.replace(final)
        return
    try:
        # A hard link fails atomically if ``final`` exists, closing the check/replace race.
        os.link(temporary, final)
    except FileExistsError as exc:
        raise OutputExistsError(f"{final} appeared while rendering; not replacing it") from exc
    except OSError:
        # Filesystems without hard links (e.g. exFAT): fall back to check-then-rename.
        if final.exists():
            raise OutputExistsError(f"{final} appeared while rendering; not replacing it") from None
        temporary.replace(final)
        return
    temporary.unlink()
