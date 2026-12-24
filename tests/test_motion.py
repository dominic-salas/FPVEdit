"""The motion between two frames: how the middle of the picture moves on its own."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fpvedit.motion import MIDDLE_X, MIDDLE_Y, YAW, MotionConfig, MotionEstimator

SIZE = (240, 136)


def _scenery(seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(0, 256, SIZE[::-1], dtype=np.uint8)
    blurred = cv2.GaussianBlur(noise, (0, 0), 3).astype(np.float32)
    return np.asarray(np.clip((blurred - blurred.mean()) * 8 + 128, 0, 255), dtype=np.uint8)


def _shifted(picture: np.ndarray, right: float) -> np.ndarray:
    move = np.array([[1, 0, right], [0, 1, 0]], dtype=np.float32)
    return np.asarray(cv2.warpAffine(picture, move, SIZE, borderMode=cv2.BORDER_REFLECT))


def _estimator(usable: np.ndarray | None = None) -> MotionEstimator:
    seen = np.ones(SIZE[::-1], dtype=bool) if usable is None else usable
    return MotionEstimator(*SIZE, seen, 60.0, MotionConfig())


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
