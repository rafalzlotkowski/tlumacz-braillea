import cv2
import numpy as np
import pytest

from config import Config
from pipeline import process
from vision import detect_dots, estimate_skew, rotate_keep_all


def test_rotate_keep_all_preserves_points_and_warp_flag():
    img = np.full((120, 160, 3), 240, dtype=np.uint8)
    xy = np.array([[80.0, 60.0], [100.0, 60.0]])
    angle = 10.0

    rot_img, pts_warped = rotate_keep_all(img, xy, angle, warp=True)
    no_img, pts_no_warp = rotate_keep_all(img, xy, angle, warp=False)

    assert rot_img is not None
    assert no_img is None
    assert np.allclose(pts_warped, pts_no_warp)
    # nowy obraz po obrocie o 10 stopni powinien być większy niż 160x120
    assert rot_img.shape[1] > 160 and rot_img.shape[0] > 120


def test_estimate_skew_recovers_angle():
    xs = np.linspace(40, 260, 12)
    rows = [
        np.column_stack([xs, np.full_like(xs, 80.0)]),
        np.column_stack([xs, np.full_like(xs, 110.0)]),
        np.column_stack([xs, np.full_like(xs, 140.0)]),
    ]
    pts = np.vstack(rows)
    img = np.zeros((220, 300, 3), dtype=np.uint8)
    _, rotated_pts = rotate_keep_all(img, pts, -8.0, warp=False)

    est = estimate_skew(rotated_pts, d=15.0, cfg=Config())
    assert abs(est - 8.0) < 1.0


def test_detect_dots_splits_merged_blob():
    mask = np.zeros((100, 100), dtype=np.uint8)
    # kilka pojedynczych kółek jako wzorzec rozmiaru
    for x in (20, 40, 60):
        cv2.circle(mask, (x, 20), 4, 255, -1)
    # jedna podłużna plama odpowiadająca ok. 2 kropkom
    cv2.ellipse(mask, (40, 60), (11, 4), 0, 0, 360, 255, -1)

    dots_split = detect_dots(mask, Config(split_blobs=True))
    dots_nosplit = detect_dots(mask, Config(split_blobs=False))

    assert len(dots_split) > len(dots_nosplit)


def test_process_raises_when_too_few_dots():
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="za mało kropek"):
        process(blank, Config())