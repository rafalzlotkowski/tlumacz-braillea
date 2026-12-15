import cv2
import numpy as np

from config import Config
from encoder import encode_text
from pipeline import process, visualize
from vision import rotate_keep_all


def render_braille_image(
    braille_obj,
    x0=120.0,
    y0=120.0,
    dx=20.0,
    d_y=20.0,
    pitch=50.0,
    line_pitch=110.0,
    dot_radius=7,
    skew_deg=0.0,
    min_w=900,
    min_h=550,
):
    """Rysuje zakodowane linie Braille'a jako wyraźne ciemne kropki na jasnym tle."""
    max_cols = max((len(line) for line in braille_obj.lines), default=1)
    n_lines = max(len(braille_obj.lines), 1)

    w = max(min_w, int(x0 + max_cols * pitch + 160))
    h = max(min_h, int(y0 + n_lines * line_pitch + 160))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = 240.0 - 15.0 * (xx / max(w, 1)) - 10.0 * (yy / max(h, 1))
    img = np.repeat(np.clip(bg, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)

    for line_idx, line in enumerate(braille_obj.lines):
        ly = y0 + line_idx * line_pitch
        for cell_idx, pat in enumerate(line):
            cx = x0 + cell_idx * pitch
            for dot_idx, val in enumerate(pat):
                if not val:
                    continue
                col = dot_idx // 3
                row = dot_idx % 3
                px = int(round(cx + col * dx))
                py = int(round(ly + row * d_y))
                cv2.circle(img, (px, py), dot_radius, (25, 25, 25), -1)

    if abs(skew_deg) > 1e-6:
        img, _ = rotate_keep_all(img, None, skew_deg, warp=True)
    return img


def test_roundtrip_natural_sentence():
    src = "dzisiaj rano pada deszcz"
    enc = encode_text(src, width=32)
    img = render_braille_image(enc, skew_deg=0.0)

    cfg = Config(min_dots_solid_fallback=4, min_dots_own_phase=4)
    res, _, _, _ = process(img, cfg)
    assert res.text == src


def test_roundtrip_multiline_with_skew():
    src = "spotkanie o 18\nwracam do domu"
    enc = encode_text(src, width=32)
    img = render_braille_image(enc, skew_deg=-3.5)

    cfg = Config(min_dots_solid_fallback=6, min_dots_own_phase=6)
    res, _, _, _ = process(img, cfg)
    assert res.text == src
    assert abs(res.angle - 3.5) < 2.0


def test_roundtrip_numbers_in_context():
    src = "pociąg o 14\nperon 3"
    enc = encode_text(src, width=32)
    img = render_braille_image(enc, skew_deg=0.0)

    cfg = Config(min_dots_solid_fallback=4, min_dots_own_phase=4)
    res, _, _, _ = process(img, cfg)
    assert res.text == src


def test_roundtrip_capitalized_words():
    src = "Kraków i Gdańsk\nważne notatki"
    enc = encode_text(src, width=32)
    img = render_braille_image(enc, skew_deg=0.0)

    cfg = Config(min_dots_solid_fallback=4, min_dots_own_phase=4)
    res, _, _, _ = process(img, cfg)
    assert res.text == src


def test_roundtrip_polish_words():
    src = "żółty liść\nświeży chleb"
    enc = encode_text(src, width=32)
    img = render_braille_image(enc, skew_deg=0.0)

    cfg = Config(min_dots_solid_fallback=4, min_dots_own_phase=4)
    res, _, _, _ = process(img, cfg)
    assert res.text == src


def test_roundtrip_visualize_output():
    src = "zakupy na dziś\nmleko i chleb"
    enc = encode_text(src, width=32)
    img = render_braille_image(enc, skew_deg=-2.0)

    cfg = Config(min_dots_solid_fallback=4, min_dots_own_phase=4)
    res, work, xy_rot, _ = process(img, cfg)
    vis = visualize(work, xy_rot, res)

    assert res.text == src
    assert isinstance(vis, np.ndarray)
    assert vis.ndim == 3 and vis.shape[2] == 3
    assert vis.shape[0] >= work.shape[0] and vis.shape[1] >= work.shape[1]
    assert vis.dtype == np.uint8