"""How wide a camera sees, told from turns: made-up scenes seen through known lenses."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from fpvedit import lens as lenses
from fpvedit.lens import Lens, LensConfig, Pair, fit, follow, misfit, moments
from fpvedit.media import MediaInfo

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
    for lens in (Lens(), Lens(155, 0.1), Lens(90, -0.1, 1.2)):
        rays = lens.rays(points)
        assert np.allclose(np.linalg.norm(rays, axis=1), 1)
        assert np.allclose(lens.points(rays), points, atol=1e-6)
    side = Lens(150, 0.1).rays(np.array([[1.0, 0.0]]))[0]
    assert np.degrees(np.arctan2(side[0], side[2])) == pytest.approx(75)


def test_a_wider_lens_reads_flips_and_yaw_short_and_rolls_in_full() -> None:
    assert Lens().reads() == pytest.approx((1, 1, 1), abs=1e-6)
    pitch, yaw, roll = Lens(150).reads()
    assert (pitch, yaw) == pytest.approx((0.75, 0.785), abs=0.02)
    assert roll == pytest.approx(1.0, abs=0.01)
    # Stretched to a wide screen, a flip moves the picture less than a yaw spin.
    pitch, yaw, _ = Lens(140, 0.0, 1.15).reads()
    assert pitch < yaw - 0.05


@pytest.mark.parametrize("lens", [Lens(105), Lens(150, 0.1), Lens(140, 0.0, 1.15)])
def test_the_lens_is_told_from_how_the_edges_move(lens: Lens) -> None:
    found = fit(_turns(lens, seed=round(lens.width)))
    assert found is not None
    assert found.width == pytest.approx(lens.width, abs=6)
    assert found.reads() == pytest.approx(lens.reads(), abs=0.05)


def test_too_little_or_no_turning_tells_nothing() -> None:
    assert fit(_turns(Lens(), seed=1, count=8)) is None
    rng = np.random.default_rng(2)
    shuffled = [(a, rng.permutation(b)) for a, b in _turns(Lens(), seed=1, count=24)]
    assert fit(shuffled) is None
    assert misfit(shuffled, Lens(), 0.01) > misfit(_turns(Lens(), 1, 4), Lens(), 0.01)


def test_the_clearest_turns_of_each_kind_are_looked_at() -> None:
    rotation = np.zeros((600, 3))
    rotation[100:130, 0] = 300.0
    rotation[200:230, 1] = -200.0
    rotation[300:330, 2] = 250.0
    rotation[400:430, 0] = 900.0  # too fast to follow
    confidence = np.full(600, 0.9)
    confidence[115:130] = 0.1
    found = moments(rotation, confidence, 60.0)
    assert found and all(
        100 <= t * 60 < 115 or 200 <= t * 60 < 230 or 300 <= t * 60 < 330 for t in found
    )
    assert min(np.diff(found)) >= LensConfig().apart_s - 1e-6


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


def test_details_are_followed_and_what_is_drawn_on_the_picture_is_not() -> None:
    noise = np.random.default_rng(3).integers(0, 256, (720, 1440), dtype=np.uint8)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3).astype(np.float32)
    world = np.clip((smooth - smooth.mean()) * 8 + 128, 0, 255).astype(np.uint8)
    lens = Lens(150)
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


def test_answers_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "flight.mp4"
    path.write_bytes(b"x")
    asked = []

    def pairs_of(tools: object, info: object, seconds: list[float]) -> tuple[list[Pair], float]:
        asked.append(len(seconds))
        return _turns(Lens(140), seed=5) if len(asked) == 1 else [], 0.75

    class Info:
        def __init__(self, path: Path) -> None:
            self.path = path

    monkeypatch.setattr(lenses, "pairs_of", pairs_of)
    turning = np.tile([200.0, 0.0, 0.0], (120, 1))
    info: MediaInfo = Info(path)  # type: ignore[assignment]
    wanted = [(info, turning, np.ones(120), 60.0)]
    first = lenses.lenses(None, wanted, cache_dir=tmp_path)  # type: ignore[arg-type]
    again = lenses.lenses(None, wanted, cache_dir=tmp_path)  # type: ignore[arg-type]
    assert first == again and first[0] is not None
    assert first[0].width == pytest.approx(140, abs=6)
    assert first[0].tall == 0.75
    assert len(asked) == 1


def test_black_bars_are_no_part_of_the_picture() -> None:
    frame = np.zeros((270, 480), np.uint8)
    frame[:, 60:420] = 90
    assert lenses._lit([frame, frame]) == (slice(0, 270), slice(60, 420))
    assert lenses._lit([np.zeros_like(frame)]) == (slice(0, 270), slice(0, 480))
