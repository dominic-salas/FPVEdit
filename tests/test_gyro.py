"""Reading an action camera's gyro log: synthetic logs whose true turning is known.

The picture's turning (as the flow measures it) is made from the same true turning, read
at two thirds of its size and moved in time, so the log has to be lined up with it."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fpvedit import attitude, gyro
from fpvedit.attitude import Attitude, Turn
from fpvedit.combo import find_tricks
from fpvedit.gyro import (
    GyroLogError,
    frame_rates,
    gyro_attitude,
    gyro_log_path,
    read_gyro_log,
    sync,
    with_gyro,
)
from fpvedit.highlights import RULES_SCALE
from fpvedit.measure import Measurements
from fpvedit.media import Tools
from fpvedit.montage import CutMap, Moment, MomentKind, MontageConfig, Shot
from fpvedit.motion import CONFIDENCE, PITCH, ROLL, USUAL_READS
from fpvedit.pairing import Alignment, Pair
from fpvedit.pipeline import (
    Clip,
    MontagePlan,
    gyro_measurements,
    measure_turns,
    named_by,
    with_camera_gyro,
)
from fpvedit.rating import ClipSignals, rate_shot
from fpvedit.trickreader import from_gyro, simulate
from fpvedit.tricks import name_measured

FPS = 60.0
RATE_HZ = 500.0
GSCALE = 0.00053263221  # rad/s per unit: the Thumb 2's +-1000 deg/s
THUMB2 = gyro.KNOWN_AXES[("thumb2", "xZY")]
TOOLS = Tools(ffmpeg="ffmpeg", ffprobe="ffprobe", ffmpeg_major=7)


def write_log(
    path: Path,
    camera_rates: np.ndarray,
    *,
    camera: str = "Thumb2",
    orientation: str = "xZY",
    axes: gyro.Mapping3 = THUMB2,
) -> Path:
    """A GCSV log at 500 Hz whose readings, mapped by ``axes``, are ``camera_rates``
    (deg/s in camera axes, one row per sample)."""
    raw = np.zeros_like(camera_rates)
    for camera_axis, (column, sign) in enumerate(axes):
        raw[:, column] = sign * camera_rates[:, camera_axis]
    units = np.clip(np.round(np.radians(raw) / GSCALE), -32767, 32767).astype(int)
    lines = [
        "GYROFLOW IMU LOG",
        "version,1.3",
        f"id,{camera}",
        f"orientation,{orientation}",
        "vendor,Runcam",
        "tscale,0.001",
        f"gscale,{GSCALE}",
        "ascale,0.00012207031",
        "t,gx,gy,gz,ax,ay,az",
    ]
    for k, (x, y, z) in enumerate(units):
        lines.append(f"{k * 2},{x},{y},{z},0,0,8192")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def true_turning(seconds: float, seed: int = 0) -> np.ndarray:
    """Smoothly varying turning (deg/s at 500 Hz) with some fast turns in it."""
    rng = np.random.default_rng(seed)
    count = round(seconds * RATE_HZ)
    noise = rng.normal(0, 1, (count, 3))
    kernel = np.hanning(101)
    smooth = np.stack([np.convolve(noise[:, a], kernel, mode="same") for a in range(3)], axis=1)
    rates = 60 * smooth / smooth.std()
    for start in rng.uniform(1, seconds - 2, 6):
        first = round(start * RATE_HZ)
        rates[first : first + 200, rng.integers(3)] += rng.choice([-1, 1]) * 700
    return rates


def picture_of(rates: np.ndarray, frames: int, offset: float) -> Measurements:
    """Measurements whose flow turning is the true ``rates`` (500 Hz) as frames show it:
    a little short through the usual lens, frame k showing the log ``offset`` seconds earlier."""
    times = np.arange(len(rates)) / RATE_HZ
    middle = 0.5 * (rates[1:] + rates[:-1])
    turned = np.vstack([np.zeros((1, 3)), np.cumsum(middle / RATE_HZ, axis=0)])
    edges = (np.arange(frames + 1) - 1) / FPS - offset
    at = np.stack([np.interp(edges, times, turned[:, a]) for a in range(3)], axis=1)
    motion = np.zeros((frames, 6))
    motion[:, PITCH : ROLL + 1] = np.array(USUAL_READS) * np.diff(at, axis=0) * FPS
    motion[:, CONFIDENCE] = 0.9
    motion[0] = np.nan
    zeros = np.zeros(frames)
    return Measurements(
        fps=FPS,
        brightness=zeros + 0.5,
        contrast=zeros + 0.2,
        noise=zeros,
        change=zeros,
        motion=motion,
        layout=np.full(frames, np.nan),
        text=np.zeros((frames, 4), dtype=np.float32),
        thumbnails=np.zeros((frames // 6, 4, 4), dtype=np.uint8),
        thumbnail_every=6,
    )


def test_a_gcsv_log_is_read_in_degrees_per_second(tmp_path: Path) -> None:
    rates = np.zeros((1000, 3))
    rates[:, 0] = 90.0  # pitch
    rates[500:, 2] = 1000.0  # roll at the sensor's limit
    log = read_gyro_log(write_log(tmp_path / "a.gcsv", rates))
    assert log.camera == "thumb2" and log.orientation == "xZY"
    assert log.rate_hz == pytest.approx(500, rel=1e-3)
    camera = gyro._camera_axes(log.rates, THUMB2)
    assert camera[10] == pytest.approx([90.0, 0.0, 0.0], abs=0.1)
    assert camera[600] == pytest.approx([90.0, 0.0, 1000.0], abs=0.1)
    assert log.clipped == 500


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("t,gx,gy,gz\n0,1,2,3\n", "not a Gyroflow IMU log"),
        ("GYROFLOW IMU LOG\ngscale,0.001\nt,ax,ay,az\n0,1,2,3\n", "no t,gx,gy,gz"),
        ("GYROFLOW IMU LOG\ntscale,0.001\nt,gx,gy,gz\n0,1,2,3\n2,1,2,3\n", "gscale"),
        ("GYROFLOW IMU LOG\ngscale,0.001\nt,gx,gy,gz\n0,1,x,3\n", "no readings"),
        ("GYROFLOW IMU LOG\ngscale,0.001\nt,gx,gy,gz\n0,1,2,3\n", "no readings"),
    ],
)
def test_a_broken_log_is_refused_with_the_reason(tmp_path: Path, text: str, problem: str) -> None:
    path = tmp_path / "bad.gcsv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(GyroLogError, match=problem):
        read_gyro_log(path)


def test_a_file_far_too_big_for_a_log_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_log(tmp_path / "a.gcsv", np.zeros((1000, 3)))
    monkeypatch.setattr(gyro, "LOG_LIMIT", 1000)
    with pytest.raises(GyroLogError, match="too big"):
        read_gyro_log(path)


def test_the_log_beside_a_recording_is_found_whatever_its_case(tmp_path: Path) -> None:
    video = tmp_path / "Thumb2_0018.MP4"
    video.write_bytes(b"")
    assert gyro_log_path(video) is None
    (tmp_path / "thumb2_0018.GCSV").write_text("x", encoding="utf-8")
    found = gyro_log_path(video)
    assert found is not None and found.name == "thumb2_0018.GCSV"


def test_each_frame_gets_the_turning_since_the_frame_before(tmp_path: Path) -> None:
    rates = np.zeros((5000, 3))  # 10 s
    rates[2500:2750, 1] = 720.0  # a yaw spin from 5.0 to 5.5 s
    log = read_gyro_log(write_log(tmp_path / "a.gcsv", rates))
    per_frame, covered = frame_rates(log, THUMB2, 600, FPS, offset=0.0)
    assert covered[1:599].all() and not covered[0]
    assert per_frame[:, 1].sum() / FPS == pytest.approx(360.0, abs=0.5)  # nothing lost
    assert per_frame[302:329, 1].mean() == pytest.approx(720.0, abs=1.0)
    # A frame showing the log half a second ahead sees the spin half a second sooner.
    sooner, _ = frame_rates(log, THUMB2, 600, FPS, offset=-0.5)
    assert sooner[272:299, 1].mean() == pytest.approx(720.0, abs=1.0)


@pytest.mark.parametrize("offset", [0.04, -0.12, 0.2])
def test_the_log_is_lined_up_with_the_picture(tmp_path: Path, offset: float) -> None:
    rates = true_turning(60.0)
    log = read_gyro_log(write_log(tmp_path / "a.gcsv", rates))
    picture = picture_of(rates, round(59 * FPS), offset)
    found = sync(log, THUMB2, picture)
    assert found.windows >= 2
    assert found.offset_at(30.0) == pytest.approx(offset, abs=0.004)
    assert found.match > 0.95


def test_a_log_that_starts_too_far_from_the_picture_is_not_forced_to_fit(tmp_path: Path) -> None:
    rates = true_turning(60.0)
    # Slow turning, as in cruising: half a second off still looks alike at the search's edge.
    slow = np.stack([np.convolve(axis, np.ones(500) / 500, "same") for axis in rates.T], axis=1)
    log = read_gyro_log(write_log(tmp_path / "a.gcsv", slow))
    found = sync(log, THUMB2, picture_of(slow, round(59 * FPS), 0.5))
    assert found.windows == 0 and found.beyond >= 2


def test_a_slow_clock_drift_is_followed(tmp_path: Path) -> None:
    rates = true_turning(120.0, seed=3)
    log = read_gyro_log(write_log(tmp_path / "a.gcsv", rates))
    # The log's clock runs 200 ppm fast: 24 ms over two minutes.
    stretched = log.__class__(**{**log.__dict__, "times": log.times * (1 + 2e-4)})
    found = sync(stretched, THUMB2, picture_of(rates, round(118 * FPS), 0.03))
    assert found.offset_at(10.0) - found.offset_at(110.0) == pytest.approx(0.02, abs=0.006)


def test_without_a_picture_to_follow_the_camera_s_usual_offset_is_used(tmp_path: Path) -> None:
    rates = true_turning(30.0)
    log = read_gyro_log(write_log(tmp_path / "a.gcsv", rates))
    dark = picture_of(rates, round(29 * FPS), 0.0)
    dark.motion[:, CONFIDENCE] = 0.0  # a night flight the flow could not follow
    found = sync(log, THUMB2, dark)
    assert found.windows == 0 and math.isnan(found.match)
    assert found.offset == gyro.KNOWN_OFFSETS["thumb2"]


def test_an_unknown_camera_s_axes_are_matched_to_the_picture(tmp_path: Path) -> None:
    rates = true_turning(40.0, seed=1)
    other: gyro.Mapping3 = ((1, 1), (2, -1), (0, -1))
    path = write_log(tmp_path / "a.gcsv", rates, camera="Other", orientation="?", axes=other)
    log = read_gyro_log(path)
    picture = picture_of(rates, round(39 * FPS), 0.05)
    assert gyro.find_axes(log, picture) == other
    still = picture_of(np.zeros_like(rates), round(39 * FPS), 0.0)
    assert gyro.find_axes(log, still) is None  # nothing to match: not used


def test_the_gyro_replaces_the_picture_s_turning_in_its_scale(tmp_path: Path) -> None:
    rates = true_turning(30.0)
    log = read_gyro_log(write_log(tmp_path / "a.gcsv", rates))
    picture = picture_of(rates, round(31 * FPS), 0.0)  # the video runs past the log
    found = gyro.GyroSync(THUMB2, 0.0, 0.0, math.nan, 0)
    measured = with_gyro(picture, log, found)
    inside, after = slice(60, 1700), slice(1850, 1860)
    assert measured.motion[inside, :3] == pytest.approx(picture.motion[inside, :3], abs=3.0)
    assert np.array_equal(measured.motion[after], picture.motion[after], equal_nan=True)
    assert np.array_equal(
        measured.motion[:, CONFIDENCE], picture.motion[:, CONFIDENCE], equal_nan=True
    )


def turn(rotation: np.ndarray, start_s: float, axis: int, degrees: float, seconds: float) -> None:
    """A turn of ``degrees`` about ``axis`` with a slow start and finish (a sine of rate)."""
    first, count = round(start_s * FPS), round(seconds * FPS)
    shape = np.sin(np.linspace(0, math.pi, count))
    rotation[first : first + count, axis] += degrees * shape / shape.sum() * FPS


def test_turns_are_measured_whole_with_their_slow_start_and_finish() -> None:
    rotation = np.zeros((900, 3))
    turn(rotation, 2.0, 0, 360, 0.9)  # back flip
    turn(rotation, 5.0, 2, -720, 1.4)  # double roll
    turn(rotation, 9.0, 0, -260, 0.8)  # three quarters of a front flip
    found = gyro_attitude(RULES_SCALE * rotation, FPS)
    assert found.source == "gyro"
    degrees = [round(t.degrees) for t in found.turns]
    assert degrees == pytest.approx([360, 720, 260], abs=6)  # the slow ends counted too
    assert [t.whole for t in found.turns] == [1, 2, 0]
    assert all(t.checked for t in found.turns)
    names = [name_measured(t, found) for t in found.turns]
    assert names == ["back flip", "double roll", "3/4 front flip"]


def test_a_flip_finished_by_levelling_out_slowly_is_still_whole() -> None:
    rotation = np.zeros((300, 3))
    turn(rotation, 1.0, 0, 300, 0.6)  # the pilot levels out the last 60 degrees slowly
    found = gyro_attitude(RULES_SCALE * rotation, FPS)
    assert [t.whole for t in found.turns] == [1]


def test_a_log_cut_off_mid_line_keeps_its_readings(tmp_path: Path) -> None:
    path = write_log(tmp_path / "Thumb2_0001.gcsv", np.full((1000, 3), 10.0))
    path.write_text(path.read_text(encoding="utf-8") + "1999,12", encoding="utf-8")
    log = read_gyro_log(path)
    assert len(log.times) == 1000 and log.skipped == 1


def test_turns_the_log_does_not_cover_are_left_to_the_picture() -> None:
    rotation = np.zeros((900, 3))
    turn(rotation, 2.0, 0, 360, 0.9)  # inside the log
    turn(rotation, 9.0, 0, 240, 0.9)  # after the log ended: a flip the picture read short
    covered = np.zeros(900, dtype=bool)
    covered[:450] = True
    found = gyro_attitude(RULES_SCALE * rotation, FPS, covered=covered)
    assert [round(t.start) for t in found.turns] == [2]  # never scaled up as if exact


def plan_of(rotations: list[np.ndarray], attitudes: list[Attitude | None]) -> MontagePlan:
    """Clips with these turning rates and measured turns, each with one shot whose flip
    at 2.2 s the flow could only call "flip"."""
    clips, shots = [], []
    for index, (rotation, found) in enumerate(zip(rotations, attitudes, strict=True)):
        count = len(rotation)
        signals = ClipSignals(
            fps=FPS,
            rate=np.linalg.norm(rotation, axis=1),
            rotation=rotation,
            speed=np.full(count, 0.5),
            approach=np.zeros(count),
            confidence=np.ones(count),
            brightness=np.full(count, 0.5),
            crashes=(),
            attitude=found,
        )
        cuts = CutMap(np.ones(count, bool), np.zeros(count), np.zeros(count, bool), signals)
        clips.append(Clip(index, object(), None, count / FPS, cuts))  # type: ignore[arg-type]
        moment = Moment(2.2, MomentKind.FLIP, 3.0, "flip")
        quality = rate_shot(0.0, 5.0, [(moment.time, moment.name)], signals)
        shots.append(Shot(index, 0.0, 5.0, 3.0, (moment,), quality))
    return MontagePlan((), tuple(clips), tuple(shots), tuple(shots), MontageConfig(), ())


def back_flip_at(seconds: float) -> Attitude:
    flip = Turn(seconds - 0.3, seconds + 0.3, (1.0, 0.0, 0.0), 350.0, 350.0, True, 1)
    return Attitude(20.0, (flip,), "gyro")


def test_a_flip_is_named_from_the_turn_measured_at_it() -> None:
    flip = Moment(2.2, MomentKind.FLIP, 3.0, "flip")
    assert named_by(flip, back_flip_at(2.2)).name == "back flip"
    assert named_by(flip, back_flip_at(4.0)).name == "flip"  # nothing measured near it
    toc = Moment(2.2, MomentKind.FLIP, 3.0, "tic-toc")
    assert named_by(toc, back_flip_at(2.2)).name == "tic-toc"  # a pattern keeps its name


def test_a_goggle_recording_takes_its_camera_s_gyro_turns_in_its_own_time() -> None:
    still = np.zeros((360, 3))
    # The camera started 1.5 s before the goggles: its flip at 3.7 s is the goggles' 2.2 s.
    plan = plan_of([still, still], [None, back_flip_at(3.7)])
    pair = Pair(goggle=0, camera=1, alignment=Alignment(1.5, 0.9, 0.5))
    clips, shots = with_camera_gyro(plan.clips, plan.shots, [pair])
    goggle = clips[0].cuts
    assert goggle is not None and goggle.signals.attitude is not None
    assert goggle.signals.attitude.turns[0].start == pytest.approx(1.9)
    assert shots[0].moments[0].name == "back flip"
    assert shots[1].moments[0].name == "flip"  # the camera's own shot is left as it was
    _, same = with_camera_gyro(plan.clips, plan.shots, [])
    assert same == list(plan.shots)


def test_paired_goggles_name_their_tricks_from_the_cameras_track() -> None:
    still = np.zeros((900, 3))
    flight = simulate.flight(["back flip"], seed=4, gap_s=2.0)
    track = from_gyro(flight.times, flight.gyro, flight.accel)
    _, start, end = flight.tricks[0]
    plan = plan_of([still, still], [None, back_flip_at(3.7)])
    camera = plan.clips[1]
    assert camera.cuts is not None
    signals = replace(camera.cuts.signals, track=track)
    camera = replace(camera, cuts=replace(camera.cuts, signals=signals))
    pair = Pair(goggle=0, camera=1, alignment=Alignment(1.5, 0.9, 0.5))
    clips, _ = with_camera_gyro([plan.clips[0], camera], plan.shots, [pair])
    goggle = clips[0].cuts
    assert goggle is not None
    found = find_tricks(goggle.signals, np.ones(len(still), dtype=bool))
    assert [name for _, _, name, *_ in found] == ["back flip"]
    assert found[0][0] == pytest.approx(start - 1.5, abs=0.3)
    assert found[0][1] == pytest.approx(end - 1.5, abs=0.3)


def test_gravity_is_not_read_for_a_clip_the_gyro_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    rotation = np.zeros((360, 3))
    rotation[120:150, 0] = 600.0  # a fast turn the gravity model would be asked about
    plan = plan_of([rotation], [back_flip_at(2.2)])
    asked: list[object] = []

    def fake(tools: Tools, wanted: list[object], **_: object) -> list[object]:
        asked.extend(wanted)
        return []

    monkeypatch.setattr(attitude, "read_gravity_in_process", fake)
    assert measure_turns(TOOLS, plan) is plan
    assert asked == []


def test_a_recording_with_a_gyro_log_beside_it_reads_its_turns_from_it(tmp_path: Path) -> None:
    rates = true_turning(30.0)
    write_log(tmp_path / "Thumb2_0001.gcsv", rates)
    picture = picture_of(rates, round(29 * FPS), 0.04)
    info = SimpleNamespace(path=tmp_path / "Thumb2_0001.mp4")
    measured, covered, notes, track = gyro_measurements(info, picture)  # type: ignore[arg-type]
    assert (
        covered is not None
        and covered[60:1700].all()
        and "lined up with the picture at +40 ms" in notes[0]
    )
    assert measured.motion[60:1700, :3] == pytest.approx(picture.motion[60:1700, :3], abs=3.0)
    bare = SimpleNamespace(path=tmp_path / "other.mp4")
    kept, covered, notes, track = gyro_measurements(bare, picture)  # type: ignore[arg-type]
    assert kept is picture and covered is None and notes == [] and track is None
    (tmp_path / "broken.gcsv").write_text("not a log", encoding="utf-8")
    broken = SimpleNamespace(path=tmp_path / "broken.mp4")
    kept, covered, notes, _ = gyro_measurements(broken, picture)  # type: ignore[arg-type]
    assert kept is picture and covered is None and "read from the picture" in notes[0]
