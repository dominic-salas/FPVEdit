"""Measuring the tricks' turns with gravity: synthetic turns whose true angle is known.

The flow is made to under-read (as blur does) and gravity before and after the turn is
what a real turn of the true angle would leave; the gravity model itself is replaced,
and `-m model` runs the real one."""

from __future__ import annotations

import dataclasses
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fpvedit import attitude, comeback
from fpvedit.attitude import (
    Attitude,
    Gravity,
    Turn,
    anchor_times,
    estimate_uptilt,
    fast_turns,
    measure,
    resolve,
)
from fpvedit.media import Tools, find_tools, probe
from fpvedit.montage import CutMap, Moment, MomentKind, MontageConfig, Shot
from fpvedit.motion import Lens
from fpvedit.pipeline import Clip, MontagePlan, keep_rated, measure_turns
from fpvedit.rating import ClipSignals, rate_shot
from fpvedit.tricks import name_measured

FPS = 60.0
UP = np.array([0.0, -math.cos(0.3), math.sin(0.3)])  # level flight, camera tilted up
TOOLS = Tools(ffmpeg="ffmpeg", ffprobe="ffprobe", ffmpeg_major=7)
PITCH, ROLL, YAW = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])


def after(axis: np.ndarray, degrees: float, up: np.ndarray = UP) -> np.ndarray:
    """Where "up" is seen once the camera has turned ``degrees`` about ``axis``."""
    return np.asarray(attitude._turned(axis / np.linalg.norm(axis), degrees) @ up)


def reading(vector: np.ndarray, unsure: float = 4.0) -> Gravity:
    return (float(vector[0]), float(vector[1]), float(vector[2])), unsure


def test_a_camera_rolling_right_sees_up_turn_to_its_left() -> None:
    # Rolled 90 degrees right, the camera's left (-x) points up: worked out by hand.
    seen = attitude._turned(ROLL, 90.0) @ np.array([0.0, -1.0, 0.0])
    assert np.allclose(seen, [-1.0, 0.0, 0.0], atol=1e-9)


@pytest.mark.parametrize(
    ("axis", "true", "flow"),
    [
        (PITCH, 360.0, 280.0),  # a back flip the blur cut short
        (-PITCH, 360.0, 380.0),  # a front flip read a little long
        (ROLL, 360.0, 150.0),  # rolls are read shortest
        (ROLL, 180.0, 140.0),  # a half roll
        (PITCH, 90.0, 85.0),
        (PITCH, 720.0, 640.0),  # a double flip
    ],
)
def test_gravity_resolves_the_true_angle(axis: np.ndarray, true: float, flow: float) -> None:
    found = resolve(axis * flow, reading(UP), reading(after(axis, true)))
    assert found is not None
    degrees, misfit = found
    assert degrees == pytest.approx(true, abs=0.5) and misfit < 0.5


def test_gravity_never_adds_a_turn_the_flow_did_not_see() -> None:
    # A double flip read as 400: the fewest whole turns that reach 85% of it is one.
    found = resolve(PITCH * 400.0, reading(UP), reading(UP))
    assert found is not None and found[0] == pytest.approx(360.0, abs=0.5)


def test_a_turn_about_the_vertical_or_an_unsure_reading_is_not_resolved() -> None:
    up = np.array([0.0, -1.0, 0.0])
    assert resolve(YAW * 300.0, reading(up), reading(up)) is None  # gravity cannot see it
    assert resolve(PITCH * 300.0, reading(UP, 15.0), reading(UP)) is None


def series(seconds: float, turns: list[tuple[float, np.ndarray, float]]) -> np.ndarray:
    """Rates (deg/s) with each (start s, axis, measured degrees) turned over 0.4 s."""
    rotation = np.zeros((round(seconds * FPS), 3))
    for start, axis, degrees in turns:
        rotation[round(start * FPS) : round((start + 0.4) * FPS)] = axis * degrees / 0.4
    return rotation


def test_measure_resolves_whole_and_part_turns() -> None:
    rotation = series(10.0, [(2.0, PITCH, 270.0), (6.0, ROLL, 150.0)])
    spans = fast_turns(rotation, FPS)
    assert len(spans) == 2
    gravity: dict[float, Gravity | None] = {}
    for t in anchor_times(spans, FPS):
        up = UP if t < 6.2 else after(ROLL, 180.0)  # whole flip, then a half roll
        gravity[round(t, 2)] = reading(up)
    found = measure(rotation, FPS, gravity)
    flip, roll = found.turns
    assert flip.checked and flip.whole == 1 and flip.degrees == pytest.approx(360, abs=1)
    assert roll.checked and roll.whole == 0 and roll.degrees == pytest.approx(180, abs=1)
    assert name_measured(flip, found) == "back flip"
    assert name_measured(roll, found) == "half roll"


def test_without_gravity_a_turn_keeps_the_flow_reading() -> None:
    rotation = series(5.0, [(2.0, PITCH, 270.0)])
    (turn,) = measure(rotation, FPS, {}).turns
    assert not turn.checked and turn.whole == 0 and turn.degrees == pytest.approx(270, abs=1)


def test_the_uptilt_comes_from_rolls_and_yaw_spins() -> None:
    u = math.radians(20.0)
    roll = (0.0, math.sin(u), math.cos(u))
    yaw = (0.0, math.cos(u), -math.sin(u))
    axes = [roll, yaw, tuple(-v for v in roll), tuple(-v for v in yaw)] * 3
    assert estimate_uptilt(axes) == pytest.approx(20.0, abs=0.1)  # type: ignore[arg-type]
    assert estimate_uptilt(axes[:3]) == attitude.AttitudeConfig().uptilt_prior  # type: ignore[arg-type]


def checked(axis: tuple[float, float, float], degrees: float, whole: int) -> Turn:
    return Turn(1.0, 1.4, axis, degrees * 0.7, degrees, True, whole, 1.0)


def test_measured_turns_are_named_on_the_quads_own_axes() -> None:
    u = math.radians(20.0)
    tilted = Attitude(20.0, ())
    assert name_measured(checked((0.0, math.sin(u), math.cos(u)), 360, 1), tilted) == "roll"
    assert name_measured(checked((0.0, math.cos(u), -math.sin(u)), 360, 1), tilted) == "yaw spin"
    assert name_measured(checked((-1.0, 0.0, 0.0), 720, 2), tilted) == "double front flip"
    assert name_measured(checked((1.0, 0.0, 0.0), 270, 0), tilted) == "3/4 back flip"
    assert name_measured(checked((1.0, 0.0, 0.0), 540, 0), tilted) == "1 1/2 back flips"


def signals(rotation: np.ndarray) -> ClipSignals:
    count = len(rotation)
    return ClipSignals(
        fps=FPS,
        rate=np.linalg.norm(rotation, axis=1),
        rotation=rotation,
        speed=np.full(count, 0.5),
        approach=np.zeros(count),
        confidence=np.ones(count),
        brightness=np.full(count, 0.5),
        crashes=(),
    )


def a_plan(rotation: np.ndarray) -> MontagePlan:
    cuts = CutMap(
        np.ones(len(rotation), bool), np.zeros(len(rotation)), np.zeros(len(rotation), bool),
        signals(rotation),
    )  # fmt: skip
    info = object()  # only passed through to the (replaced) reader
    clip = Clip(0, info, None, len(rotation) / FPS, cuts)  # type: ignore[arg-type]
    moment = Moment(2.2, MomentKind.FLIP, 3.0, "flip")
    quality = rate_shot(0.0, 5.0, [(moment.time, moment.name)], cuts.signals)
    shot = Shot(0, 0.0, 5.0, 3.0, (moment,), quality)
    return MontagePlan((), (clip,), (shot,), (shot,), MontageConfig(), ())


def test_measure_turns_renames_and_rates_the_flips_again(monkeypatch: pytest.MonkeyPatch) -> None:
    rotation = series(6.0, [(2.0, PITCH, 150.0)])  # a flip the flow read as 150 degrees
    plan = a_plan(rotation)
    before = plan.shots[0].quality
    assert before is not None and before.clean < 1.0  # the flow made it look short

    def fake(
        tools: Tools, wanted: list[attitude.Wanted], **_: object
    ) -> list[dict[float, Gravity | None]]:
        return [{round(t, 2): reading(UP) for t in one.times} for one in wanted]

    monkeypatch.setattr(comeback, "find_all", lambda _, wanted, **_kw: [[] for _ in wanted])
    monkeypatch.setattr(attitude, "read_gravity_in_process", fake)
    measured = measure_turns(TOOLS, plan)
    shot = measured.shots[0]
    assert shot.moments[0].name == "back flip"
    assert shot.quality is not None and shot.quality.clean > before.clean  # it came round
    cuts = measured.clips[0].cuts
    assert cuts is not None and cuts.signals.attitude is not None
    # --keep-intermediates writes what was measured, for anyone tuning the names.
    turns = cuts.signals.attitude.to_json()["turns"]
    assert turns[0]["checked"] and turns[0]["whole"] == 1


def looking(degrees: float) -> np.ndarray:
    """ "Up" as seen by a camera looking ``degrees`` above the horizon (below if negative)."""
    angle = math.radians(degrees)
    return np.array([0.0, -math.cos(angle), math.sin(angle)])


@pytest.mark.parametrize(
    ("up", "name"),
    [
        (looking(35.0), "trippy spin"),  # a reverse orbit: the camera looks up
        (looking(-30.0), "tornado dive"),
        (looking(0.0), "roll"),  # level: a roll over the ground keeps its name
    ],
)
def test_a_slow_lens_spin_is_named_by_where_the_camera_looked(
    monkeypatch: pytest.MonkeyPatch, up: np.ndarray, name: str
) -> None:
    rotation = np.zeros((int(6 * FPS), 3))
    rotation[int(1.0 * FPS) : int(4.0 * FPS)] = ROLL * 150.0  # 450 degrees over 3 s
    plan = a_plan(rotation)
    spin = Moment(2.2, MomentKind.SPIN, 1.0, "spin")
    turn = Moment(2.42, MomentKind.FLIP, 3.0, "roll")  # a turn inside the same spin
    shot = dataclasses.replace(plan.shots[0], moments=(spin, turn))
    plan = dataclasses.replace(plan, shots=(shot,), candidates=(shot,))
    asked: list[float] = []

    def fake(
        tools: Tools, wanted: list[attitude.Wanted], **_: object
    ) -> list[dict[float, Gravity | None]]:
        asked.extend(t for one in wanted for t in one.times)
        return [{round(t, 2): reading(up) for t in one.times} for one in wanted]

    monkeypatch.setattr(attitude, "read_gravity_in_process", fake)
    monkeypatch.setattr(comeback, "turns_to_check", lambda _: [])  # there is no recording
    measured = measure_turns(TOOLS, plan)
    assert len([t for t in asked if 1.0 <= t <= 4.0]) >= 5  # gravity is read through it
    moments = measured.shots[0].moments
    assert moments[1].name == name
    assert moments[0].name == (name if name != "roll" else "spin")


def test_a_slow_lens_spin_without_gravity_is_neither_a_trippy_spin_nor_a_tornado_dive() -> None:
    rotation = np.zeros((int(6 * FPS), 3))
    rotation[int(1.0 * FPS) : int(4.0 * FPS)] = ROLL * 150.0
    found = Attitude(20.0, ())  # gravity read nowhere near the spin
    assert attitude.spin_look(found, 1.0, 4.0) is None
    assert attitude.spin_look(None, 1.0, 4.0) is None
    level = dataclasses.replace(found, looks=((2.0, math.sin(math.radians(4.0))),))
    assert attitude.spin_look(level, 1.0, 4.0) is None  # about level: a plain roll


def test_without_the_gravity_model_names_stay_and_a_note_says_why() -> None:
    plan = a_plan(series(6.0, [(2.0, PITCH, 150.0)]))
    judged = keep_rated(TOOLS, plan, min_stars=1)
    assert judged.shots[0].moments[0].name == "flip"
    assert any("gravity model is not installed" in note for note in judged.warnings)


def test_gravity_readings_are_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    info = type("Info", (), {"path": video})()
    calls: list[float] = []

    class Model:
        on_gpu = True

        def __init__(self, device: str) -> None:
            pass

        def __call__(self, frames: list[np.ndarray], focal: float | None) -> list[Gravity]:
            calls.extend(1.0 for _ in frames)
            return [reading(UP) for _ in frames]

    monkeypatch.setattr(attitude, "GravityModel", Model)
    monkeypatch.setattr(attitude, "grab_picture", lambda *_: np.zeros((4, 4, 3), np.uint8))
    wanted = [(info, [1.0, 2.0])]
    first = attitude.read_gravity(TOOLS, wanted, cache_dir=tmp_path)
    again = attitude.read_gravity(TOOLS, wanted, cache_dir=tmp_path)
    assert first == again and len(calls) == 2  # the second answer came from the cache
    assert first[0][1.0] is not None


def test_a_picture_turned_a_quarter_is_read_only_on_a_gpu_and_turned_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    info = type("Info", (), {"path": video})()

    class Model:
        on_gpu = False

        def __init__(self, device: str) -> None:
            pass

        def __call__(self, frames: list[np.ndarray], focal: float | None) -> list[Gravity]:
            # Says up is where the picture is brightest: the middle of an edge.
            found = []
            for frame in frames:
                row, column = np.unravel_index(int(frame[..., 0].argmax()), frame.shape[:2])
                x, y = float(column) - 1.0, float(row) - 1.0
                found.append(((x, y, 0.0), 3.0))
            return found

    picture = np.zeros((3, 3, 3), np.uint8)
    picture[1, 2] = 255  # the right edge is up: rolled a quarter to the left
    monkeypatch.setattr(attitude, "GravityModel", Model)
    monkeypatch.setattr(attitude, "grab_picture", lambda *_: picture)
    wanted = [
        attitude.Wanted(info, [1.0]),
        attitude.Wanted(info, [1.0], turned=True, extra=True),
    ]
    plain, turned = attitude.read_gravity(TOOLS, wanted)
    assert plain[1.0] == ((1.0, 0.0, 0.0), 3.0) and turned == {}
    Model.on_gpu = True
    plain, turned = attitude.read_gravity(TOOLS, wanted)
    assert plain == turned == {1.0: ((1.0, 0.0, 0.0), 3.0)}


def test_a_picture_with_a_guess_is_read_upright_and_turned_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    info = type("Info", (), {"path": video})()
    shown: list[tuple[tuple[int, ...], float | None]] = []

    class Model:
        on_gpu = True

        def __init__(self, device: str) -> None:
            pass

        def __call__(self, frames: list[np.ndarray], focal: float | None) -> list[Gravity]:
            shown.extend((frame.shape, focal) for frame in frames)
            return [((0.0, -1.0, 0.0), 3.0) for _ in frames]  # "that is level"

    monkeypatch.setattr(attitude, "GravityModel", Model)
    monkeypatch.setattr(attitude, "grab_picture", lambda *_: np.zeros((36, 64, 3), np.uint8))
    on_its_side = (0.98, 0.0, 0.2)
    asked = attitude.Wanted(info, [1.0], extra=True, guesses=[on_its_side], lens=Lens())
    (found,) = attitude.read_gravity(TOOLS, [asked], cache_dir=tmp_path)
    reading = found[1.0]
    assert reading is not None
    assert np.array(reading[0]) == pytest.approx(np.array(on_its_side), abs=0.05)
    ((shape, focal),) = shown
    assert shape == (attitude.VIEW, attitude.VIEW, 3) and focal is not None
    assert attitude.read_gravity(TOOLS, [asked], cache_dir=tmp_path) == [found]
    assert len(shown) == 1  # the second time from the cache


def test_gravity_is_read_often_only_where_the_quad_turned() -> None:
    rotation = np.zeros((int(20 * FPS), 3))
    rotation[int(10 * FPS) : int(11 * FPS)] = ROLL * 360.0
    busy, calm = attitude.grid_times(rotation, FPS)
    assert 9.25 <= busy[0] <= 9.75 and 11.25 <= busy[-1] <= 11.75
    assert np.allclose(np.diff(busy), 1 / attitude.GRID_HZ)
    assert calm[:3] == [0.0, 1.0, 2.0] and not set(busy) & set(calm)


def test_many_pictures_are_decoded_in_one_run(tmp_path: Path) -> None:
    """The frames of one run are the ones looked up one at a time."""
    tools = find_tools()
    video = tmp_path / "a.mp4"
    subprocess.run(
        [
            *(tools.ffmpeg, "-v", "error", "-f", "lavfi"),
            *("-i", "testsrc2=size=320x180:rate=30:duration=3"),
            *("-pix_fmt", "yuv420p", str(video)),
        ],
        check=True,
    )
    info = probe(tools, video)
    times = [0.0, 0.5, 0.75, 2.5]
    run = dict(attitude.grab_run(tools, info, times))
    assert sorted(run) == times
    for seconds, frame in run.items():
        alone = attitude.grab_picture(tools, info, seconds)
        assert frame is not None and alone is not None and frame.shape == alone.shape
        assert np.abs(frame.astype(float) - alone.astype(float)).mean() < 6


@pytest.mark.model
def test_the_real_gravity_model_reads_a_level_and_a_rolled_picture() -> None:
    import cv2

    if not attitude.available():
        pytest.skip("the ml extra is not installed")
    rng = np.random.default_rng(0)
    # A floor below a bright sky with vertical posts: a scene with an obvious horizon.
    frame = np.full((360, 480, 3), 200, np.uint8)
    frame[180:] = rng.integers(60, 110, (180, 480, 3), dtype=np.uint8)
    for x in range(40, 480, 80):
        frame[60:300, x : x + 12] = 30
    model = attitude.GravityModel()
    level = np.array(model([frame])[0][0], dtype=np.float64)
    turned: np.ndarray = cv2.warpAffine(
        frame, cv2.getRotationMatrix2D((240, 180), 30, 1.0), (480, 360),
        borderMode=cv2.BORDER_REFLECT,
    )  # fmt: skip
    rolled = np.array(model([np.asarray(turned, np.uint8)])[0][0], dtype=np.float64)
    assert np.degrees(np.arccos(np.clip(after(ROLL, 30.0, level) @ rolled, -1, 1))) < 12


TILT = math.degrees(0.3)  # the camera's up-tilt that `UP` shows in level flight


def body_rates(*moves: tuple[str, float, float]) -> np.ndarray:
    """Camera rates (deg/s) at `FPS` for turns about the quad's own axes, one after the
    other: (axis "roll" or "yaw", degrees, seconds)."""
    axes = {
        "roll": np.array([0.0, math.sin(0.3), math.cos(0.3)]),
        "yaw": attitude.yaw_axis(TILT),
    }
    parts = [np.zeros((30, 3))]
    for axis, degrees, seconds in moves:
        frames = round(seconds * FPS)
        parts.append(np.tile(axes[axis] * degrees / seconds, (frames, 1)))
    parts.append(np.zeros((30, 3)))
    return np.vstack(parts)


MAKITA = (("roll", 90, 0.25), ("yaw", 360, 0.8), ("roll", -90, 0.25))


def test_a_yaw_spin_on_the_quads_side_is_seen_as_side_yaw() -> None:
    assert attitude.side_yaw(body_rates(*MAKITA), FPS, tuple(UP), TILT) == pytest.approx(
        360, abs=15
    )
    # Flat, upside down, or a roll: no yaw on its side.
    assert attitude.side_yaw(body_rates(("yaw", 360, 0.8)), FPS, tuple(UP), TILT) < 1
    upside_down = (("roll", 180, 0.4), ("yaw", 360, 0.8), ("roll", -180, 0.4))
    assert attitude.side_yaw(body_rates(*upside_down), FPS, tuple(UP), TILT) < 1
    assert attitude.side_yaw(body_rates(("roll", 360, 0.6)), FPS, tuple(UP), TILT) < 1


def test_a_makita_flip_is_named_from_gravity_carried_through_the_turn() -> None:
    true = body_rates(*MAKITA)
    flow = true * 0.7  # blur under-reads
    spans = fast_turns(flow, FPS)
    assert len(spans) == 1
    gravity: dict[float, Gravity | None] = dict.fromkeys(
        anchor_times(spans, FPS), ((float(UP[0]), float(UP[1]), float(UP[2])), 2.0)
    )
    found = measure(flow, FPS, gravity)
    (turn,) = found.turns
    assert turn.side_yaw == pytest.approx(360, abs=30)
    tilted = dataclasses.replace(found, uptilt=TILT)
    assert name_measured(turn, tilted) == "makita flip"
    # The same spin flat stays a yaw spin.
    flat = body_rates(("yaw", 360, 0.8)) * 0.7
    gravity = dict.fromkeys(
        anchor_times(fast_turns(flat, FPS), FPS), ((float(UP[0]), float(UP[1]), float(UP[2])), 2.0)
    )
    (spin,) = measure(flat, FPS, gravity).turns
    assert spin.side_yaw < 1
    assert name_measured(dataclasses.replace(spin, checked=True, whole=1), tilted) == "yaw spin"


def test_gyro_turns_get_their_side_yaw_from_a_reading_before_them() -> None:
    true = body_rates(*MAKITA)
    start, end = 30 / FPS, (len(true) - 30) / FPS
    turn = Turn(start, end, tuple(attitude.yaw_axis(TILT)), 360.0, 360.0, True, 1)
    found = Attitude(TILT, (turn,), source="gyro")
    assert attitude.yawing(found, turn)
    reading = ((float(UP[0]), float(UP[1]), float(UP[2])), 2.0)
    gravity: dict[float, Gravity | None] = {round(start - 0.2, 2): reading}
    (sided,) = attitude.with_side_yaw(found, true, FPS, gravity).turns
    assert sided.side_yaw == pytest.approx(360, abs=30)
    assert name_measured(sided, found) == "makita flip"
    # No reading before it, or an unsure one: unknown, so it stays a yaw spin.
    (unknown,) = attitude.with_side_yaw(found, true, FPS, {}).turns
    assert unknown.side_yaw == 0 and name_measured(unknown, found) == "yaw spin"
    unsure = {round(start - 0.2, 2): (reading[0], 30.0)}
    (unknown,) = attitude.with_side_yaw(found, true, FPS, unsure).turns
    assert unknown.side_yaw == 0


def test_a_makita_flip_moment_is_renamed_though_gravity_could_not_settle_its_angle() -> None:
    from fpvedit.pipeline import named_by

    turn = Turn(1.0, 2.3, tuple(attitude.yaw_axis(TILT)), 250.0, 250.0, side_yaw=370.0)
    found = Attitude(TILT, (turn,))
    moment = Moment(1.6, MomentKind.FLIP, 1.0, trick="yaw spin")
    assert named_by(moment, found).trick == "makita flip"
    flat = Attitude(TILT, (dataclasses.replace(turn, side_yaw=0.0),))
    assert named_by(moment, flat).trick == "yaw spin"  # unchecked and not on its side


def test_a_turn_on_all_three_axes_at_once_is_a_rodeo_flip() -> None:
    tilted = Attitude(0.0, ())
    third = 1 / math.sqrt(3)
    assert name_measured(checked((third, third, third), 360, 1), tilted) == "rodeo flip"
    # Two axes only: a flip and a roll at once is a laser flip.
    half = 1 / math.sqrt(2)
    assert name_measured(checked((-half, 0.0, half), 360, 1), tilted) == "laser flip"


@pytest.mark.parametrize("lens", [Lens(), Lens(110, 0.95, 1.02)])
@pytest.mark.parametrize("up", [(0.0, -1.0, 0.0), (0.9, 0.1, 0.42), (-0.2, 0.8, -0.56)])
def test_a_picture_is_turned_upright_for_the_gravity_model(
    lens: Lens, up: tuple[float, float, float]
) -> None:
    above = np.array(up) / np.linalg.norm(up)
    ys, xs = np.mgrid[0:360, 0:640]
    points = np.column_stack([xs.ravel() - 319.5, ys.ravel() - 179.5]) / 320
    height = np.degrees(np.arcsin(np.clip(lens.rays(points) @ above, -1, 1))).reshape(360, 640)
    gray = np.clip(128 + height, 0, 255)  # one shade a degree above the horizon
    frame = np.repeat(gray[:, :, None], 3, axis=2).astype(np.uint8)
    view, turn, focal = attitude.upright_view(frame, lens, up)
    x, y, z = turn.T @ above
    assert x == pytest.approx(0, abs=1e-6) and y < 0  # upright
    assert abs(z) <= max(1e-6, abs(above[2]) - 0.05)  # and nearer to level
    middle = attitude.VIEW // 2
    for row in (middle - 40, middle, middle + 40):
        ray = np.array([0.0, (row - (attitude.VIEW - 1) / 2) / focal, 1.0])
        shade = 128 + math.degrees(math.asin(float(ray @ [x, y, z]) / np.linalg.norm(ray)))
        assert float(view[row, middle, 0]) == pytest.approx(shade, abs=1.5)
