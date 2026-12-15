import numpy as np

from config import Config
from lattice import decode_lattice, group_lines, split_by_gap
from letters import cell


def make_braille_line_dots(word_patterns, x0=50.0, y0=60.0, dx=8.0, d_y=10.0, pitch=24.0):
    """Generuje współrzędne (x, y) kropek dla jednej linii komórek."""
    pts = []
    for k, pat in enumerate(word_patterns):
        cx = x0 + k * pitch
        for idx, val in enumerate(pat):
            if not val:
                continue
            col = idx // 3   # 0: lewa, 1: prawa
            row = idx % 3    # 0..2: góra..dół
            pts.append((cx + col * dx, y0 + row * d_y))
    return np.array(pts, dtype=float)


def test_split_by_gap_and_group_lines():
    vals = np.array([10.0, 11.0, 30.0, 31.0])
    groups = split_by_gap(vals, eps=5.0)
    assert [len(g) for g in groups] == [2, 2]

    line1 = make_braille_line_dots([cell("1"), cell("12")], y0=50.0)
    line2 = make_braille_line_dots([cell("14"), cell("145")], y0=120.0)
    xy = np.vstack([line1, line2])

    lines = group_lines(xy, d0=10.0, cfg=Config())
    assert len(lines) == 2


def test_decode_lattice_roundtrip_single_line():
    # używamy wzorców z kropkami w różnych rzędach 
    pats = [cell("123"), cell("145"), cell(""), cell("12")]
    xy = make_braille_line_dots(pats, x0=40.0, y0=50.0, dx=10.0, d_y=10.0, pitch=24.0)
    cfg = Config(min_dots_solid_fallback=3)
    res = decode_lattice(xy, d0=10.0, cfg=cfg)
    assert res.text == "ld b"