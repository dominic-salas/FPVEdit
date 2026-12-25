"""The view before a fast turn against the view after it."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from fpvedit import comeback
from fpvedit.motion import FisheyeCamera
from fpvedit.trickreader.strokes import Stroke
from fpvedit.trickreader.track import (
    SameScene,
    body_from_camera,
    from_picture,
)

FPS = 60.0
SIZE = (320, 180)


Vector = tuple[float, float, float]
Picture = NDArray[np.uint8]


def _world(seed: int = 0) -> Picture:
    """A picture of everything around the camera: longitude across, latitude down."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (720, 1440)).astype(np.float32)
    scene = cv2.GaussianBlur(noise, (0, 0), 3) * 6 + cv2.GaussianBlur(noise, (0, 0), 12) * 20
    return np.asarray(np.clip(scene * 40 + 120, 0, 255), np.uint8)


def _picture(world: Picture, vector: Vector, logo: bool = False) -> Picture:
    """What a camera turned by the rotation ``vector`` (deg) sees of the world."""
    width, height = SIZE
    ys, xs = np.mgrid[0:height, 0:width]
    points = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    turned, _ = cv2.Rodrigues(np.radians(np.array(vector, dtype=np.float64)))
    rays = FisheyeCamera(width, height, 120.0).rays(points) @ turned.T
    across = (np.degrees(np.arctan2(rays[:, 0], rays[:, 2])) + 180.0) * 4.0
    down = (np.degrees(np.arcsin(np.clip(rays[:, 1], -1, 1))) + 90.0) * 4.0
    picture = cv2.remap(
        world,
        across.reshape(height, width).astype(np.float32),
        down.reshape(height, width).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    if logo:
        rng = np.random.default_rng(5)
        picture[20:100, 20:140] = np.kron(rng.integers(0, 2, (20, 30)) * 200, np.ones((4, 4)))
    return np.asarray(picture, np.uint8)


def _views(
    world: Picture, vectors: list[Vector], start: float, logo: bool = False
) -> list[tuple[float, Picture]]:
    return [(start + k / 30, _picture(world, v, logo)) for k, v in enumerate(vectors)]


@pytest.mark.parametrize("turned", [(0.0, 25.0, 0.0), (12.0, -8.0, 30.0)])
def test_two_views_of_one_scene_say_how_the_camera_turned(turned: Vector) -> None:
    world = _world()
    before = _views(world, [(0, 0, 0), (0, 0.5, 0), (0, 1, 0)], 1.0)
    after = _views(world, [turned] * 3, 2.0)
    scene = comeback.compare(before, after)
    assert scene is not None
    # The camera turned one way, so the scene turned the other.
    assert scene.turned == pytest.approx([-v for v in turned], abs=2.5)
    assert 1.0 <= scene.start < 1.1 and 2.0 <= scene.end < 2.1


def test_other_scenes_and_burned_in_pictures_say_nothing() -> None:
    before = _views(_world(1), [(0, 0, 0)] * 3, 1.0, logo=True)
    after = _views(_world(2), [(0, 0, 0)] * 3, 2.0, logo=True)
    assert comeback.compare(before, after) is None


def _stroke(start: float, end: float, degrees: float, peak: float) -> Stroke:
    nan = math.nan
    return Stroke(
        *(start, end, (0.0, 1.0, 0.0), degrees, degrees / (end - start), peak),
        *(nan, nan, nan, nan, 0.0, nan, nan, nan, 1.0),
    )


def test_fast_turns_are_checked_alone_and_in_one_go() -> None:
    turns = comeback.turns_to_check(
        [
            _stroke(1.0, 1.5, 200, 500),
            _stroke(1.55, 2.0, 100, 400),  # goes on: only the two together are far enough
            _stroke(4.0, 5.0, 300, 200),  # slow: the flow reads it well
            _stroke(7.0, 7.5, 170, 900),
        ]
    )
    assert [(t.start, t.end) for t in turns] == [(1.0, 2.0), (1.0, 1.5), (7.0, 7.5)]


def _spin(
    degrees: float, share: float, uptilt: float = 20.0
) -> tuple[NDArray[np.float64], SameScene, float]:
    """A yaw spin of ``degrees`` in a second, the flow reading ``share`` of it."""
    rate = np.zeros((180, 3))
    rate[60:120, 1] = np.hanning(60) / np.hanning(60).sum() * degrees * FPS
    onto = body_from_camera(np.eye(3), uptilt)  # rows: the camera's axes in the quad's
    seen = np.radians(-degrees)
    turned = onto @ np.array([0.0, math.remainder(seen, 2 * math.pi), 0.0])
    x, y, z = np.degrees(turned)
    return rate @ onto.T * share, SameScene(50 / FPS, 130 / FPS, (x, y, z), 5.0), uptilt


@pytest.mark.parametrize(("degrees", "share"), [(360, 0.55), (360, 0.8), (400, 0.6), (720, 0.7)])
def test_a_blurred_spin_is_put_right_by_the_view_it_comes_back_to(
    degrees: float, share: float
) -> None:
    flow, scene, uptilt = _spin(degrees, share)
    alone = from_picture(flow, FPS, uptilt=uptilt)
    known = from_picture(flow, FPS, uptilt=uptilt, scenes=[scene])
    assert abs(alone.rates[:, 1].sum() / FPS) < 0.9 * degrees or share == 0.8
    assert known.rates[:, 1].sum() / FPS == pytest.approx(degrees, abs=8)


def test_a_view_no_likely_turning_comes_back_to_is_left_out() -> None:
    flow, scene, uptilt = _spin(360, 0.8)
    wrong = SameScene(scene.start, scene.end, (120.0, 0.0, 0.0), 5.0)
    alone = from_picture(flow, FPS, uptilt=uptilt)
    known = from_picture(flow, FPS, uptilt=uptilt, scenes=[wrong])
    assert known.rates == pytest.approx(alone.rates)


def test_answers_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "a.mp4"
    video.write_bytes(b"1")
    info: Any = SimpleNamespace(path=video)
    scene = SameScene(1.0, 2.0, (1.0, 2.0, 3.0), 5.0)
    asked: list[comeback.Turn] = []
    tools: Any = None

    def find(tools: Any, info: Any, turn: comeback.Turn, lens: Any) -> SameScene | None:
        asked.append(turn)
        return scene if turn.start == 1.0 else None

    monkeypatch.setattr(comeback, "find", find)
    turns = [comeback.Turn(1.0, 2.0), comeback.Turn(5.0, 6.0)]
    for _ in range(2):
        found = comeback.find_all(tools, [(info, turns, None)], cache_dir=tmp_path)
        assert found == [[scene]]
    assert len(asked) == 2
