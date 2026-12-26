"""How wide a camera sees, told from turns: made-up scenes seen through known lenses."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from fpvedit.lens import Pair, fit, follow, lens_of, misfit, recall, remember, telling
from fpvedit.measure import Pairs, decode_frames
from fpvedit.media import MediaInfo, VideoStream, find_tools, probe
from fpvedit.motion import Lens
from fpvedit.picture import Area
from media_fixtures import ffmpeg_available

Picture = NDArray[np.uint8]
TALL = 9 / 16


def _turns(lens: Lens, seed: int, count: int = 30) -> list[Pair]:
    """Details of scenes near and far through a turning, moving camera with noise, a few of
    them followed wrongly."""
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(count):
        points = rng.uniform([-1, -TALL], [1, TALL], (120, 2))
        turn = cv2.Rodrigues(np.radians(rng.normal(0, 4, 3)))[0]
        step = rng.normal(0, 0.01, 3) / np.exp(rng.normal(0, 0.7, (120, 1)))
        end = lens.points((lens.rays(points) + step) @ turn.T)
        end += rng.normal(0, 0.002, end.shape)
        wrong = rng.random(120) < 0.1
        end[wrong] += rng.normal(0, 0.1, (int(wrong.sum()), 2))
        pairs.append((points, end))
    return pairs


def test_a_lens_takes_points_to_rays_and_back() -> None:
    points = np.random.default_rng(0).uniform(-1, 1, (50, 2)) * [1, TALL]
    for lens in (Lens(), Lens(155, 0.4), Lens(100, 1.0), Lens(90, -0.4, 1.2)):
        rays = lens.rays(points)
        assert np.allclose(np.linalg.norm(rays, axis=1), 1)
        assert np.allclose(lens.points(rays), points, atol=1e-6)
    side = Lens(150, 0.5).rays(np.array([[1.0, 0.0]]))[0]
    assert np.degrees(np.arctan2(side[0], side[2])) == pytest.approx(75)


def test_a_lens_that_keeps_lines_straight_is_a_curve_of_one() -> None:
    points = np.column_stack([np.linspace(-1, 1, 9), np.full(9, 0.4)])
    rays = Lens(100, 1.0).rays(points)
    assert rays[:, 1] / rays[:, 2] == pytest.approx(0.4 * np.tan(np.radians(50)))


@pytest.mark.parametrize("lens", [Lens(130), Lens(105, 1.0), Lens(140, 0.0, 1.15)])
def test_the_lens_is_told_from_how_the_edges_move(lens: Lens) -> None:
    found = fit(_turns(lens, seed=round(lens.width)))
    assert found is not None
    reach = np.array([0.25, 0.5, 0.75, 1.0])
    assert found.angle(reach) == pytest.approx(lens.angle(reach), rel=0.05)
    assert found.stretch == pytest.approx(lens.stretch, abs=0.04)


def test_too_little_or_no_turning_tells_nothing() -> None:
    assert fit(_turns(Lens(), seed=1, count=8)) is None
    rng = np.random.default_rng(2)
    shuffled = [(a, rng.permutation(b)) for a, b in _turns(Lens(), seed=1, count=24)]
    assert fit(shuffled) is None
    assert misfit(shuffled, Lens(), 0.01) > misfit(_turns(Lens(), 1, 4), Lens(), 0.01)


def test_only_clear_turns_tell_and_the_furthest_first() -> None:
    rng = np.random.default_rng(4)
    points = rng.uniform([-1, -TALL], [1, TALL], (80, 2))

    def turned(degrees: float) -> Pair:
        turn = cv2.Rodrigues(np.radians([degrees, 0.0, 0.0]))[0]
        return points, Lens(150).points(Lens(150).rays(points) @ turn.T)

    nowhere = points, points + rng.normal(0, 0.2, points.shape)
    pairs = [turned(3.0), turned(0.5), nowhere, turned(8.0)]
    found = telling(pairs)
    assert [pair is pairs[3] or pair is pairs[0] for pair in found] == [True, True]
    assert found[0] is pairs[3]


def _picture(world: Picture, lens: Lens, turn: NDArray[np.float64]) -> Picture:
    """A 480 px wide picture of ``world`` (all round, 0.25 degrees a pixel)."""
    across, down = np.meshgrid(np.arange(480), np.arange(270))
    points = np.column_stack([across.ravel() - 239.5, down.ravel() - 134.5]) / 240
    rays = lens.rays(points) @ turn
    x = (np.degrees(np.arctan2(rays[:, 0], rays[:, 2])) + 180) * 4
    y = (np.degrees(np.arcsin(np.clip(rays[:, 1], -1, 1))) + 90) * 4
    shape = (270, 480)
    look = x.reshape(shape).astype(np.float32), y.reshape(shape).astype(np.float32)
    return np.asarray(cv2.remap(world, *look, cv2.INTER_LINEAR), dtype=np.uint8)


def _world() -> Picture:
    noise = np.random.default_rng(3).integers(0, 256, (720, 1440), dtype=np.uint8)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3).astype(np.float32)
    return np.asarray(np.clip((smooth - smooth.mean()) * 8 + 128, 0, 255), dtype=np.uint8)


def test_details_are_followed_and_what_is_drawn_on_the_picture_is_not() -> None:
    world, lens = _world(), Lens(150)
    turn = np.asarray(cv2.Rodrigues(np.radians([4.0, 1.0, 0.0]))[0], dtype=np.float64)
    before, after = _picture(world, lens, np.eye(3)), _picture(world, lens, turn)
    for frame in (before, after):
        cv2.putText(frame, "11.8V", (20, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    pair = follow(before, after)
    assert pair is not None
    start, end = pair
    truth = lens.points(lens.rays(start) @ turn.T)
    assert np.median(np.linalg.norm(end - truth, axis=1)) * 240 < 0.5
    assert np.linalg.norm(end - start, axis=1).min() * 240 > 0.5
    assert follow(before, before) is None


def test_a_night_flight_takes_the_lens_of_the_same_kind_of_recording(tmp_path: Path) -> None:
    def info(name: str, width: int = 3840) -> MediaInfo:
        path = tmp_path / name
        path.write_bytes(name.encode())
        stream = VideoStream(0, "h264", width, 2160, Fraction(60), 1.0)
        return MediaInfo(path, "mov", 60.0, 0.0, stream, None)

    area = Area(0, 0, 3840, 2160)
    folder = tmp_path / "cache"
    assert recall(folder, info("night.mp4"), area) is None
    lenses = [Lens(105, 1.0), Lens(120), Lens(104, 0.95, 1.02)]
    for k, lens in enumerate(lenses):
        remember(folder, info(f"day{k}.mp4"), area, lens)
        remember(folder, info(f"day{k}.mp4"), area, lens)  # again: still one of three
    assert recall(folder, info("night.mp4"), area) == lenses[2]  # half way out, the middle one
    assert recall(folder, info("other.mp4", 1920), area) is None
    (folder / "3840x2160-178.bad.lens.json").write_text("{")
    assert recall(folder, info("night.mp4"), area) is not None


@pytest.mark.integration
@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH")
def test_a_recording_tells_its_lens_in_one_run_through_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera that looks around for 22 seconds, filmed through a known lens."""
    world, lens, tools = _world(), Lens(140), find_tools()
    pictures, looks = [], np.eye(3)
    for k in range(220):
        step = np.radians([3 * np.cos(k / 9), 2.5, 3 * np.sin(k / 7)])
        looks = np.asarray(cv2.Rodrigues(step)[0], dtype=np.float64) @ looks
        pictures.append(_picture(world, lens, looks).tobytes())
    path = tmp_path / "around.mp4"
    command = [
        *(tools.ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "480x270"),
        *("-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)),
    ]
    subprocess.run(command, input=b"".join(pictures), check=True, capture_output=True)
    decoded: list[Pairs | None] = []
    shares: list[float] = []

    def counted(*args: Any) -> Any:
        decoded.append(args[-1])
        return decode_frames(*args)

    monkeypatch.setattr("fpvedit.lens.decode_frames", counted)
    found = lens_of(tools, probe(tools, path), Area(0, 0, 480, 270), progress=shares.append)
    assert found is not None
    reach = np.array([0.5, 1.0])
    assert found.angle(reach) == pytest.approx(lens.angle(reach), rel=0.05)
    assert decoded == [Pairs(step=5, start=2, later=1)], "the recording is opened once"
    assert shares == sorted(shares) and shares[-1] <= 1.0
