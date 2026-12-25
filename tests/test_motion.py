"""The motion between two frames: how the middle of the picture moves on its own."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fpvedit.motion import (
    CONFIDENCE,
    MIDDLE_X,
    MIDDLE_Y,
    PITCH,
    ROLL,
    SHUTTER,
    YAW,
    Lens,
    MotionConfig,
    MotionEstimator,
)

SIZE = (240, 136)


def _scenery(seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(0, 256, SIZE[::-1], dtype=np.uint8)
    blurred = cv2.GaussianBlur(noise, (0, 0), 3).astype(np.float32)
    return np.asarray(np.clip((blurred - blurred.mean()) * 8 + 128, 0, 255), dtype=np.uint8)


def _shifted(picture: np.ndarray, right: float) -> np.ndarray:
    move = np.array([[1, 0, right], [0, 1, 0]], dtype=np.float32)
    return np.asarray(cv2.warpAffine(picture, move, SIZE, borderMode=cv2.BORDER_REFLECT))


def _estimator(usable: np.ndarray | None = None, lens: Lens | None = None) -> MotionEstimator:
    seen = np.ones(SIZE[::-1], dtype=bool) if usable is None else usable
    estimator = MotionEstimator(*SIZE, seen, 60.0, MotionConfig(), lens)
    estimator.shutter = 0.0  # these made-up pictures are seen at once, not row by row
    return estimator


def test_the_middle_moves_with_the_picture_or_stays() -> None:
    before = _scenery(1)
    after = _shifted(before, 3.0)
    motion = _estimator()(before, after)
    # 3 px at 2 px a degree, 60 times a second; the scenery going right is a turn left.
    assert motion[MIDDLE_X] == pytest.approx(90, abs=8)
    assert motion[MIDDLE_Y] == pytest.approx(0, abs=5)
    assert motion[YAW] == pytest.approx(-90, abs=15)
    # Something in the middle that stays there while the rest goes past.
    after[34:102, 80:160] = before[34:102, 80:160]
    motion = _estimator()(before, after)
    assert abs(motion[MIDDLE_X]) < 8
    assert motion[YAW] < -60


def test_a_bare_or_covered_middle_is_not_known() -> None:
    before = _scenery(2)
    covered = np.ones(SIZE[::-1], dtype=bool)
    covered[30:106, 70:170] = False
    motion = _estimator(covered)(before, _shifted(before, 3.0))
    assert np.isnan(motion[[MIDDLE_X, MIDDLE_Y]]).all()
    assert np.isfinite(motion[YAW])


def _turned(picture: np.ndarray, rates: np.ndarray, fps: float) -> np.ndarray:
    """What the camera sees a frame later, turning at ``rates`` (pitch, yaw, roll, deg/s)."""
    camera = _estimator().camera
    ys, xs = np.mgrid[0 : SIZE[1], 0 : SIZE[0]]
    rays = camera.rays(np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32))
    turn, _ = cv2.Rodrigues(np.radians(rates) / fps)
    across, down = camera.pixels(rays @ turn.T).T.reshape(2, SIZE[1], SIZE[0])
    return np.asarray(cv2.remap(picture, across, down, cv2.INTER_LINEAR, borderValue=128))


@pytest.mark.parametrize("rates", [(800, 0, 0), (0, 0, -1000), (150, 500, 600), (-60, 20, 90)])
def test_a_snapped_turn_is_measured_in_full(rates: tuple[float, float, float]) -> None:
    before = _scenery(3)
    estimator = _estimator()
    for share in (0.2, 0.45, 0.7, 0.9, 1.0):  # sped up over five frames, as a flip is
        now = np.array(rates) * share
        motion = estimator(before, _turned(before, now, 60.0))
        assert motion[[PITCH, YAW, ROLL]] == pytest.approx(
            now, abs=0.06 * float(np.linalg.norm(now)) + 3
        )
    assert motion[[PITCH, YAW, ROLL]] == pytest.approx(
        np.array(rates), abs=0.02 * float(np.linalg.norm(rates)) + 3
    )
    assert motion[CONFIDENCE] > 0.5


@pytest.mark.parametrize("rate", [110, 150, 250])
def test_what_stays_still_does_not_shorten_a_slow_turn(rate: float) -> None:
    before = _scenery(5)
    after = _turned(before, np.array([0.0, rate, 0.0]), 60.0)
    after[:, 90:150] = before[:, 90:150]  # a quarter of the picture hangs on the quad
    motion = _estimator()(before, after)
    assert motion[YAW] == pytest.approx(rate, abs=0.04 * rate)


@pytest.mark.parametrize("lens", [Lens(), Lens(110, 0.95, 1.02), Lens(127, 0.42), Lens(115, -0.35)])
def test_the_middle_of_a_picture_moves_as_the_lens_draws_it(lens: Lens) -> None:
    before = _scenery(7)
    estimator = _estimator(lens=lens)
    ys, xs = np.mgrid[0 : SIZE[1], 0 : SIZE[0]]
    rays = estimator.camera.rays(np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32))
    turn, _ = cv2.Rodrigues(np.radians([0.0, 100.0, 0.0]) / 60.0)
    across, down = estimator.camera.pixels(rays @ turn.T).T.reshape(2, SIZE[1], SIZE[0])
    after = np.asarray(cv2.remap(before, across, down, cv2.INTER_LINEAR), dtype=np.uint8)
    motion = estimator(before, after)
    assert -motion[MIDDLE_X] / lens.centre == pytest.approx(100, abs=6)
    assert motion[YAW] == pytest.approx(100, abs=4)


@pytest.mark.parametrize("pitch", [700.0, -700.0])
def test_rows_read_one_after_the_other_do_not_stretch_a_turn(pitch: float) -> None:
    before = _scenery(3)
    estimator = _estimator()
    estimator.shutter = SHUTTER
    ys, xs = np.mgrid[0 : SIZE[1], 0 : SIZE[0]]
    rays = estimator.camera.rays(np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32))

    def seen(start: float) -> np.ndarray:
        """The scenery as a sensor sees it that starts to read ``start`` frames in."""
        looks = np.empty_like(rays)
        for row in range(SIZE[1]):
            when = start + SHUTTER * (row / SIZE[1] - 0.5)
            turn, _ = cv2.Rodrigues(np.radians([pitch, 0.0, 0.0]) * when / 60.0)
            looks[ys.ravel() == row] = rays[ys.ravel() == row] @ turn.T
        across, down = estimator.camera.pixels(looks).T.reshape(2, SIZE[1], SIZE[0])
        return np.asarray(cv2.remap(before, across, down, cv2.INTER_LINEAR), dtype=np.uint8)

    motion = estimator(seen(-0.5), seen(0.5))
    assert motion[PITCH] == pytest.approx(pitch, abs=0.04 * abs(pitch))
