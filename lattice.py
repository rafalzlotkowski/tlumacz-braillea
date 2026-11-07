"""Geometria siatki: z wyprostowanych kropek"""
from dataclasses import dataclass, field

import numpy as np

from config import Config
from letters import decode_cells


@dataclass
class Cell:
    pattern: tuple
    bbox: tuple
    char: str = ""


@dataclass
class Result:
    text: str = ""
    lines: list = field(default_factory=list)
    d: float = 0.0
    cell_pitch_ratio: float = 0.0
    angle: float = 0.0


def split_by_gap(values, eps):
    """Grupy indeksów posortowanych wartości; cięcie tam, gdzie luka > eps."""
    values = np.asarray(values, float)
    if values.size == 0:
        return []
    order = np.argsort(values, kind="stable")
    breaks = np.where(np.diff(values[order]) > eps)[0] + 1
    return np.split(order, breaks)


def resolve_line_tops(centers_per_line, d_y):
    """Dla każdej linii tekstu wyznacza y górnego rzędu (punkty 1 i 4)."""
    full = [i for i, c in enumerate(centers_per_line)
            if len(c) == 3 and np.all(np.abs(np.diff(c) - d_y) < 0.25 * d_y)]
    full_tops = [centers_per_line[i][0] for i in full]

    adj = [centers_per_line[j][0] - centers_per_line[i][0]
           for i, j in zip(full, full[1:]) if j == i + 1]
    pitch = float(np.median(adj)) if adj else 4.0 * d_y

    tops = []
    for c in centers_per_line:
        c0 = c[0]
        if len(c) >= 3 or not full_tops:
            tops.append(c0)
            continue
        best = None
        for shift in range(3):
            t = c0 - shift * d_y
            if any(round((ci - t) / d_y) > 2 for ci in c):
                continue
            ref = min(full_tops, key=lambda r: abs(r - t))
            n = round((t - ref) / pitch)
            err = abs(t - (ref + n * pitch))
            if best is None or err < best[0]:
                best = (err, t)
        tops.append(best[1] if best else c0)
    return tops


def _circ(u, a, period):
    return np.abs((u - a + period / 2) % period - period / 2)


def fit_line(xs, d, p_range, dx_range):
    """Siatka całej linii: rozstaw komórek P, szerokość komórki dx i faza. Zwraca (P, dx, x0)."""
    xs = np.sort(np.asarray(xs, float))
    xmin = float(xs[0])
    u0 = xs - xmin
    best = (np.inf, None)
    for P in np.arange(p_range[0], p_range[1], 0.25):
        u = u0 % P
        phases = np.arange(0.0, P, 1.0)
        for dx in np.arange(dx_range[0], dx_range[1] + 1e-9, 1.0):
            cap = 0.35 * dx
            r = np.minimum(_circ(u[:, None], phases[None, :], P),
                           _circ(u[:, None], phases[None, :] + dx, P))
            cost = (np.minimum(r, cap) ** 2).sum(axis=0)
            i = int(np.argmin(cost))
            if cost[i] < best[0]:
                best = (float(cost[i]), (P, dx, xmin + phases[i]))
    P, dx, x0 = best[1]
    for _ in range(3):
        k0 = np.round((xs - x0) / P)
        k1 = np.round((xs - x0 - dx) / P)
        e0 = np.abs(xs - x0 - k0 * P)
        e1 = np.abs(xs - x0 - dx - k1 * P)
        c = (e1 < e0).astype(int)
        k = np.where(c == 1, k1, k0)
        ok = np.minimum(e0, e1) < 0.35 * dx
        if ok.sum() < 6 or np.ptp(k[ok]) < 2:
            break
        A = np.column_stack([np.ones(ok.sum()), k[ok], c[ok]])
        x0, P, dx = [float(v) for v in np.linalg.lstsq(A, xs[ok], rcond=None)[0]]
    return P, dx, x0


def assign_cells(xs, x0, P, dx):
    """Numer komórki k i kolumna c (0/1) dla każdej kropki; k liczone od najmniejszego."""
    k0 = np.round((xs - x0) / P)
    k1 = np.round((xs - x0 - dx) / P)
    e0 = np.abs(xs - x0 - k0 * P)
    e1 = np.abs(xs - x0 - dx - k1 * P)
    use1 = e1 < e0
    k = np.where(use1, k1, k0).astype(int)
    return k, use1.astype(int)


def decode_lattice(xy, d0, cfg: Config):
    """Dopasowanie siatki do (już wyprostowanych) kropek i dekodowanie; siatka liczona dla całej linii."""
    groups = group_lines(xy, d0, cfg)
    centers = []
    for g in groups:
        ys = xy[g, 1]
        centers.append([float(np.median(ys[r]))
                        for r in split_by_gap(ys, cfg.row_gap_factor * d0)])

    gaps = [np.diff(c) for c in centers if len(c) == 3]
    gaps = np.concatenate(gaps) if gaps else np.array([])
    gaps = gaps[(gaps > 0.6 * d0) & (gaps < 1.6 * d0)]
    d_y = float(np.median(gaps)) if len(gaps) else d0

    tops = resolve_line_tops(centers, d_y)

    p_range = (cfg.cell_pitch_range[0] * d_y, cfg.cell_pitch_range[1] * d_y)
    dx_range = (0.85 * d_y, 1.15 * d_y)
    first = [fit_line(xy[g, 0], d_y, p_range, dx_range) if len(g) >= 8 else None for g in groups]
    good = [(len(g), f) for g, f in zip(groups, first) if f]
    solid = [f for n, f in good if n >= 25] or [f for n, f in good]
    if solid:
        P_g = float(np.median([f[0] for f in solid]))
        dx_g = float(np.median([f[1] for f in solid]))
    else:
        P_g, dx_g = 2.4 * d_y, d_y
    near = (0.97 * P_g, 1.03 * P_g)
    fits = [fit_line(xy[g, 0], d_y, near, (0.9 * dx_g, 1.1 * dx_g)) if len(g) else None
            for g in groups]

    ang = [2 * np.pi * (f[2] % f[0]) / f[0] for g, f in zip(groups, fits) if f and len(g) >= 25]
    phase_g = None
    if ang:
        phase_g = float(np.angle(np.mean(np.exp(1j * np.array(ang)))) * P_g / (2 * np.pi))
        for i, g in enumerate(groups):
            if len(g) < 12:
                m = round((float(xy[g, 0].min()) - phase_g) / P_g)
                fits[i] = (P_g, dx_g, phase_g + m * P_g)

    result = Result(d=d_y, cell_pitch_ratio=P_g / d_y)
    pad = 0.5 * d_y
    for g, top, fit in zip(groups, tops, fits):
        if fit is None:
            result.lines.append([])
            continue
        P, dx, x0 = fit
        xs, ys = xy[g, 0], xy[g, 1]
        if len(g) >= 12:
            slope, _ = np.polyfit(xs, ys, 1)
            ys = ys - slope * (xs - xs.mean())
        k, c = assign_cells(xs, x0, P, dx)
        kmin = int(k.min())
        k -= kmin
        x0 += kmin * P
        r = np.clip(np.round((ys - top) / d_y), 0, 2).astype(int)
        grids = {}
        for ki, ci, ri in zip(k, c, r):
            grids.setdefault(int(ki), [0] * 6)[int(ri + 3 * ci)] = 1
        cells = []
        for i in range(int(k.max()) + 1):
            xl = x0 + i * P
            cells.append(Cell(tuple(grids.get(i, [0] * 6)),
                              (xl - pad, top - pad, xl + dx + pad, top + 2 * d_y + pad)))
        for cl, ch in zip(cells, decode_cells([c_.pattern for c_ in cells])):
            cl.char = ch
        result.lines.append(cells)

    result.text = "\n".join("".join(c.char for c in line).rstrip() for line in result.lines)
    return result

def group_lines(xy, d0, cfg: Config):
    """Grupy indeksów kropek należących do tej samej linii tekstu.
    Linie dzielone w szerokich pasach x i śledzone między pasami."""
    x, y = xy[:, 0], xy[:, 1]
    W = 16.0 * d0                      # ~6 komórek: środkowy rząd prawie zawsze niepusty
    strip = np.floor((x - x.min()) / W).astype(int)
    thr = 2.2 * d0                     # max odległość klastra od środka linii
    tracks = []                        # {"cy": float, "idx": [...]}

    for s in range(int(strip.max()) + 1):
        idx = np.where(strip == s)[0]
        if idx.size == 0:
            continue
        clusters = [idx[g] for g in split_by_gap(y[idx], cfg.line_gap_factor * d0)]
        touched = {}
        for c in clusters:
            cy = float(np.median(y[c]))
            best, bd = None, thr
            for ti, t in enumerate(tracks):
                dd = abs(cy - t["cy"])
                if dd < bd:
                    best, bd = ti, dd
            if best is None:
                tracks.append({"cy": cy, "idx": []})
                best = len(tracks) - 1
            touched.setdefault(best, []).append(c)

        for ti, cs in touched.items():
            members = np.concatenate(cs)
            t = tracks[ti]
            first = not t["idx"]
            t["idx"].extend(members.tolist())
            med = float(np.median(y[members]))
            if first:
                t["cy"] = med
            elif np.ptp(y[members]) >= 1.5 * d0:      # tylko pełnowymiarowe klastry
                t["cy"] = 0.5 * t["cy"] + 0.5 * med

    tracks = [t for t in tracks if t["idx"]]
    tracks.sort(key=lambda t: float(np.mean(y[t["idx"]])))
    return [np.array(t["idx"]) for t in tracks]
    