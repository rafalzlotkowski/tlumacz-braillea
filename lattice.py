"""Dopasowanie siatki komórek do wyprostowanych kropek i dekodowanie."""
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
    """Dzieli wartości na grupy tam, gdzie luka między sąsiednimi przekracza eps."""
    values = np.asarray(values, float)
    if values.size == 0:
        return []
    order = np.argsort(values, kind="stable")
    breaks = np.where(np.diff(values[order]) > eps)[0] + 1
    return np.split(order, breaks)


def group_lines(xy, d0, cfg: Config):
    """Przypisuje kropki do linii tekstu. Linie szukamy osobno w szerokich pionowych
    pasach i śledzimy od pasa do pasa, więc lekkie pochylenie ich nie skleja."""
    x, y = xy[:, 0], xy[:, 1]
    strip = np.floor((x - x.min()) / (16.0 * d0)).astype(int)   # pas ma ok. 6 komórek
    thr = 2.2 * d0                     # tyle najwyżej może dzielić klaster od środka linii
    tracks = []                        # linia: {"cy": środek y, "idx": indeksy kropek}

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
            elif np.ptp(y[members]) >= 1.5 * d0:      # środek poprawiają tylko klastry o pełnej wysokości
                t["cy"] = 0.5 * t["cy"] + 0.5 * med
            t["idx"].extend(members.tolist())

    tracks = [t for t in tracks if t["idx"]]
    tracks.sort(key=lambda t: float(np.mean(y[t["idx"]])))
    return [np.array(t["idx"]) for t in tracks]


def resolve_line_tops(centers_per_line, d_y):
    """Wysokość górnego rzędu (punkty 1 i 4) dla każdej linii."""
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
    """Dla każdej kropki: numer komórki i kolumna w komórce (0 lub 1)."""
    k0 = np.round((xs - x0) / P)
    k1 = np.round((xs - x0 - dx) / P)
    use1 = np.abs(xs - x0 - dx - k1 * P) < np.abs(xs - x0 - k0 * P)
    return np.where(use1, k1, k0).astype(int), use1.astype(int)


def fit_line(xs, p_range, dx_range):
    """Dopasowuje siatkę do całej linii. Zwraca (P, dx, x0): rozstaw komórek, szerokość komórki i położenie pierwszej."""
    xs = np.sort(np.asarray(xs, float))
    xmin = float(xs[0])
    u0 = xs - xmin
    best = (np.inf, None)
    for P in np.arange(p_range[0], p_range[1], 0.25):
        u = u0 % P
        phases = np.arange(0.0, P, 1.0)
        for dx in np.arange(dx_range[0], dx_range[1] + 1e-9, 1.0):
            r = np.minimum(_circ(u[:, None], phases[None, :], P),
                           _circ(u[:, None], phases[None, :] + dx, P))
            cost = (np.minimum(r, 0.35 * dx) ** 2).sum(axis=0)
            i = int(np.argmin(cost))
            if cost[i] < best[0]:
                best = (float(cost[i]), (P, dx, xmin + phases[i]))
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
    """Dzieli kropki na linie, dopasowuje siatkę do każdej z nich i dekoduje tekst."""
    groups = group_lines(xy, d0, cfg)
    centers = [[float(np.median(xy[g, 1][r]))
                for r in split_by_gap(xy[g, 1], cfg.row_gap_factor * d0)] for g in groups]

    gaps = np.concatenate([np.diff(c) for c in centers if len(c) == 3] or [np.array([])])
    gaps = gaps[(gaps > 0.6 * d0) & (gaps < 1.6 * d0)]
    d_y = float(np.median(gaps)) if len(gaps) else d0

    tops = resolve_line_tops(centers, d_y)

    p_range = (cfg.cell_pitch_range[0] * d_y, cfg.cell_pitch_range[1] * d_y)
    first = [fit_line(xy[g, 0], p_range, (0.85 * d_y, 1.15 * d_y)) if len(g) >= 8 else None
             for g in groups]
    good = [(len(g), f) for g, f in zip(groups, first) if f]
    solid = [f for n, f in good if n >= 25] or [f for n, f in good]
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
        k, c = assign_cells(xs, x0, P, dx)
        kmin = int(k.min())
        k -= kmin
        x0 += kmin * P
        r = np.clip(np.round((ys - top) / d_y), 0, 2).astype(int)
        grids = {}
        for ki, ci, ri in zip(k, c, r):
            grids.setdefault(int(ki), [0] * 6)[int(ri + 3 * ci)] = 1
        pats = [tuple(grids.get(i, [0] * 6)) for i in range(int(k.max()) + 1)]
        result.lines.append([
            Cell(p, (x0 + i * P - pad, top - pad, x0 + i * P + dx + pad, top + 2 * d_y + pad), ch)
            for i, (p, ch) in enumerate(zip(pats, decode_cells(pats)))])

    result.text = "\n".join("".join(c.char for c in line).rstrip() for line in result.lines)
    return result