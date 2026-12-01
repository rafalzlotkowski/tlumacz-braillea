# Dopasowanie siatki komórek do wyprostowanych kropek i dekodowanie.
#
# Oznaczenia używane w całym pliku:
#   d0  - typowa odległość między sąsiednimi kropkami (px), z nn_distance
#   d_y - odstęp między rzędami kropek w komórce (px), wyznaczany w decode_lattice
#   P   - rozstaw komórek w linii (px)
#   dx  - odstęp między lewą a prawą kolumną kropek w komórce (px)
# Komórka ma 2 kolumny x 3 rzędy; kropki 1-3 to lewa kolumna, 4-6 prawa,
# stąd indeks kropki w komórce = rząd + 3 * kolumna.
from dataclasses import dataclass, field

import numpy as np

from config import Config
from letters import decode_cells


@dataclass
class Cell:
    pattern: tuple  # 6 wartości 0/1, kolejność jak numery kropek 1-6
    bbox: tuple     # (x1, y1, x2, y2) w px obrazu po prostowaniu
    char: str = ""


@dataclass
class Result:
    text: str = ""
    lines: list = field(default_factory=list)
    d: float = 0.0
    cell_pitch_ratio: float = 0.0  # P / d_y, standardowo ok. 2.4
    angle: float = 0.0             # uzupełniane w pipeline.process


def split_by_gap(values, eps):
    values = np.asarray(values, float)
    if values.size == 0:
        return []
    order = np.argsort(values, kind="stable")
    breaks = np.where(np.diff(values[order]) > eps)[0] + 1
    return np.split(order, breaks)


def group_lines(xy, d0, cfg: Config):
    x, y = xy[:, 0], xy[:, 1]
    strip = np.floor((x - x.min()) / (16.0 * d0)).astype(int)
    thr = 2.2 * d0
    tracks = []

    for s in range(int(strip.max()) + 1):
        idx = np.where(strip == s)[0]
        if idx.size == 0:
            continue
        touched = {}
        for g in split_by_gap(y[idx], cfg.line_gap_factor * d0):
            c = idx[g]
            cy = float(np.median(y[c]))
            dists = [abs(cy - t["cy"]) for t in tracks]
            best = int(np.argmin(dists)) if dists and min(dists) < thr else None
            if best is None:
                tracks.append({"cy": cy, "idx": []})
                best = len(tracks) - 1
            touched.setdefault(best, []).append(c)

        for ti, cs in touched.items():
            members = np.concatenate(cs)
            t = tracks[ti]
            med = float(np.median(y[members]))
            if not t["idx"]:
                t["cy"] = med
            elif np.ptp(y[members]) >= 1.5 * d0:
                t["cy"] = 0.5 * t["cy"] + 0.5 * med
            t["idx"].extend(members.tolist())

    tracks = [t for t in tracks if t["idx"]]
    tracks.sort(key=lambda t: float(np.mean(y[t["idx"]])))
    return [np.array(t["idx"]) for t in tracks]


def resolve_line_tops(centers_per_line, d_y):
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
            err = abs(t - (ref + round((t - ref) / pitch) * pitch))
            if best is None or err < best[0]:
                best = (err, t)
        tops.append(best[1] if best else c0)
    return tops


def _circ(u, a, period):
    return np.abs((u - a + period / 2) % period - period / 2)


def assign_cells(xs, x0, P, dx):
    k0 = np.round((xs - x0) / P)
    k1 = np.round((xs - x0 - dx) / P)
    use1 = np.abs(xs - x0 - dx - k1 * P) < np.abs(xs - x0 - k0 * P)
    return np.where(use1, k1, k0).astype(int), use1.astype(int)


def track_cells(xs, x0, P, dx):
    k, c, off = np.zeros(len(xs), int), np.zeros(len(xs), int), np.zeros(len(xs))
    recent, shift = [], 0.0
    for i in np.argsort(xs):
        u = xs[i] - x0 - shift
        k0, k1 = round(u / P), round((u - dx) / P)
        ci = int(abs(u - dx - k1 * P) < abs(u - k0 * P))
        k[i], c[i] = (k1 if ci else k0), ci
        off[i] = xs[i] - x0 - k[i] * P - ci * dx
        recent.append(off[i])
        shift = float(np.median(recent[-6:]))
    return k, c, off


def fit_line(xs, p_range, dx_range):
    xs = np.sort(np.asarray(xs, float))
    xmin = float(xs[0])
    u0 = xs - xmin
    dxs = np.arange(dx_range[0], dx_range[1] + 1e-9, 1.0)
    n_dx = len(dxs)
    best = (np.inf, None)

    for P in np.arange(p_range[0], p_range[1], 0.25):
        u = (u0 % P)[:, None]
        phases = np.arange(0.0, P, 1.0)
        n_ph = len(phases)
        shifts = dxs[0] + np.arange(n_ph + n_dx - 1)
        left2 = _circ(u, phases[None, :], P) ** 2
        right2 = _circ(u, shifts[None, :], P) ** 2
        for j in range(n_dx):
            clip = 0.35 * dxs[j]
            cost = np.minimum(np.minimum(left2, right2[:, j:j + n_ph]), clip * clip).sum(axis=0)
            i = int(np.argmin(cost))
            if cost[i] < best[0]:
                best = (float(cost[i]), (P, dxs[j], xmin + phases[i]))
    P, dx, x0 = best[1]

    for _ in range(3):
        k, c = assign_cells(xs, x0, P, dx)
        ok = np.abs(xs - x0 - c * dx - k * P) < 0.35 * dx
        if ok.sum() < 6 or np.ptp(k[ok]) < 2:
            break
        A = np.column_stack([np.ones(ok.sum()), k[ok], c[ok]])
        x0, P, dx = [float(v) for v in np.linalg.lstsq(A, xs[ok], rcond=None)[0]]
    return P, dx, x0


def decode_lattice(xy, d0, cfg: Config):
    groups = [g for g in group_lines(xy, d0, cfg) if len(g) >= 3]
    centers = [[float(np.median(xy[g, 1][r]))
                for r in split_by_gap(xy[g, 1], cfg.row_gap_factor * d0)] for g in groups]

    gaps = np.concatenate([np.diff(c) for c in centers if len(c) == 3] or [np.array([])])
    gaps = gaps[(gaps > 0.6 * d0) & (gaps < 1.6 * d0)]
    d_y = float(np.median(gaps)) if len(gaps) else d0

    tops = resolve_line_tops(centers, d_y)

    p_range = (cfg.cell_pitch_range[0] * d_y, cfg.cell_pitch_range[1] * d_y)
    pool = [g for g in groups if len(g) >= 25] or [g for g in groups if len(g) >= 8]
    solid = [fit_line(xy[g, 0], p_range, (0.85 * d_y, 1.15 * d_y)) for g in pool]

    if solid:
        P_g = float(np.median([f[0] for f in solid]))
        dx_g = float(np.median([f[1] for f in solid]))
    else:
        P_g, dx_g = 2.4 * d_y, d_y

    fits = [fit_line(xy[g, 0], (0.97 * P_g, 1.03 * P_g), (0.9 * dx_g, 1.1 * dx_g)) if len(g) else None
            for g in groups]

    ang = [2 * np.pi * (f[2] % f[0]) / f[0] for g, f in zip(groups, fits) if f and len(g) >= 25]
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
        k, c, off = track_cells(xs, x0, P, dx)

        kmin = int(k.min())
        k -= kmin
        x0 += kmin * P

        r = np.clip(np.round((ys - top) / d_y), 0, 2).astype(int)
        grids = {}
        for ki, ci, ri in zip(k, c, r):
            grids.setdefault(int(ki), [0] * 6)[int(ri + 3 * ci)] = 1
        n = int(k.max()) + 1
        pats = [tuple(grids.get(i, [0] * 6)) for i in range(n)]

        known = np.unique(k)
        shift = np.interp(np.arange(n), known, [off[k == ki].mean() for ki in known])
        result.lines.append([
            Cell(p, (xl - pad, top - pad, xl + dx + pad, top + 2 * d_y + pad), ch)
            for i, (p, ch) in enumerate(zip(pats, decode_cells(pats)))
            for xl in [x0 + i * P + shift[i]]])

    result.text = "\n".join("".join(c.char for c in line).rstrip() for line in result.lines)
    return result