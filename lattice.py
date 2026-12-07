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

# --- stałe algorytmu ---
# group_lines: grupowanie kropek w linie tekstu (jednostka: d0)
STRIP_WIDTH = 16.0          # szerokość pionowego pasa, w którym szukamy fragmentów linii
TRACK_MATCH = 2.2           # max odległość środka fragmentu od istniejącego toru linii
TRACK_UPDATE_SPAN = 1.5     # fragment o rozrzucie y >= tego aktualizuje środek toru
TRACK_UPDATE_WEIGHT = 0.5   # waga nowego środka przy aktualizacji toru (reszta: stary)

# resolve_line_tops: pozycja górnego rzędu linii (jednostka: d_y)
FULL_LINE_TOL = 0.25        # tolerancja odstępów rzędów, by uznać linię za pełną
FALLBACK_LINE_PITCH = 4.0   # założony rozstaw linii, gdy brak sąsiadujących pełnych linii

# track_cells: śledzenie dryfu siatki w obrębie linii
DRIFT_WINDOW = 6           # liczba ostatnich kropek w medianie dryfu

# fit_line: dopasowanie (P, dx, x0) do współrzędnych x
P_STEP = 0.25               # krok przeszukiwania rozstawu komórek P (px)
RESIDUAL_CLIP = 0.35        # obcięcie kosztu pojedynczej kropki (* dx), odporność na outliery
INLIER_FRAC = 0.35          # kropka jest "swoja", jeśli leży bliżej niż to (* dx) od siatki
REFINE_ITERS = 3            # iteracje udoskonalania metodą najmniejszych kwadratów
REFINE_MIN_POINTS = 6       # min. liczba kropek-inlierów do udoskonalania
REFINE_MIN_SPAN = 2         # min. rozpiętość indeksów komórek (ptp(k)) do udoskonalania

# decode_lattice
FALLBACK_PITCH_RATIO = 2.4  # standardowy stosunek P / d_y, gdy brak długich linii
CELL_PAD = 0.5              # margines ramki komórki (* d_y)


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
    """Dzieli wartości na grupy rozdzielone przerwą > eps.
    Zwraca listę tablic indeksów (do oryginalnej tablicy `values`), każda grupa
    to spójny przedział po posortowaniu.
    """
    values = np.asarray(values, float)
    if values.size == 0:
        return []
    order = np.argsort(values, kind="stable")
    breaks = np.where(np.diff(values[order]) > eps)[0] + 1
    return np.split(order, breaks)


def group_lines(xy, d0, cfg: Config):
    """Grupuje kropki w linie tekstu; zwraca tablice indeksów, od górnej linii do dolnej.
    Obraz jest cięty na pionowe pasy. W każdym pasie kropki dzielone są po przerwach
    w y na fragmenty, a każdy fragment trafia do najbliższego "toru" (linii) albo
    zakłada nowy. Dzięki pasom algorytm toleruje niewielki resztkowy skos linii.
    """
    x, y = xy[:, 0], xy[:, 1]
    strip = np.floor((x - x.min()) / (STRIP_WIDTH * d0)).astype(int)
    thr = TRACK_MATCH * d0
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
            elif np.ptp(y[members]) >= TRACK_UPDATE_SPAN * d0:
                t["cy"] = (1 - TRACK_UPDATE_WEIGHT) * t["cy"] + TRACK_UPDATE_WEIGHT * med
            t["idx"].extend(members.tolist())

    tracks = [t for t in tracks if t["idx"]]
    tracks.sort(key=lambda t: float(np.mean(y[t["idx"]])))
    return [np.array(t["idx"]) for t in tracks]


def resolve_line_tops(centers_per_line, d_y):
    """Wyznacza y górnego rzędu każdej linii (nawet gdy brakuje górnych rzędów kropek).
    Dla linii z 3 rzędami to po prostu pierwszy środek. Dla niepełnych sprawdza
    przesunięcia o 0-2 rzędy i wybiera to, które najlepiej pasuje do siatki
    zbudowanej z odstępu między sąsiednimi pełnymi liniami.
    """
    full = [i for i, c in enumerate(centers_per_line)
            if len(c) == 3 and np.all(np.abs(np.diff(c) - d_y) < FULL_LINE_TOL * d_y)]
    full_tops = [centers_per_line[i][0] for i in full]

    adj = [centers_per_line[j][0] - centers_per_line[i][0]
           for i, j in zip(full, full[1:]) if j == i + 1]
    pitch = float(np.median(adj)) if adj else FALLBACK_LINE_PITCH * d_y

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
    """Odległość kołowa między u i a na okręgu o długości `period` (zawsze 0..period/2)."""
    return np.abs((u - a + period / 2) % period - period / 2)


def assign_cells(xs, x0, P, dx):
    """Przypisuje każdą kropkę do komórki i kolumny przy stałej siatce (bez dryfu).
    Zwraca `(k, c)`: indeks komórki i kolumnę (0 = lewa, 1 = prawa), wybierając
    tę z dwóch hipotez, która leży bliżej węzła siatki.
    """
    k0 = np.round((xs - x0) / P)
    k1 = np.round((xs - x0 - dx) / P)
    use1 = np.abs(xs - x0 - dx - k1 * P) < np.abs(xs - x0 - k0 * P)
    return np.where(use1, k1, k0).astype(int), use1.astype(int)


def track_cells(xs, x0, P, dx):
    """Jak `assign_cells`, ale z korektą dryfu siatki wzdłuż linii.
    Kropki przetwarzane są od lewej; przesunięcie to mediana błędów ostatnich
    `DRIFT_WINDOW` kropek. Zwraca `(k, c, off)`, gdzie `off` to rezydualne
    odchylenie x kropki od węzła siatki (potem interpolowane dla pustych komórek).
    """
    k, c, off = np.zeros(len(xs), int), np.zeros(len(xs), int), np.zeros(len(xs))
    recent, shift = [], 0.0
    for i in np.argsort(xs):
        u = xs[i] - x0 - shift
        k0, k1 = round(u / P), round((u - dx) / P)
        ci = int(abs(u - dx - k1 * P) < abs(u - k0 * P))
        k[i], c[i] = (k1 if ci else k0), ci
        off[i] = xs[i] - x0 - k[i] * P - ci * dx
        recent.append(off[i])
        shift = float(np.median(recent[-DRIFT_WINDOW:]))
    return k, c, off


def fit_line(xs, p_range, dx_range):
    """Dopasowuje do współrzędnych x jednej linii siatkę (P, dx, x0).
    P to rozstaw komórek, dx odstęp kolumn w komórce, x0 pozycja lewej kolumny
    pierwszej komórki. Etap 1: pełne przeszukanie P, dx i fazy z funkcją kosztu
    obciętą (odporną na outliery); każda kropka jest albo w lewej, albo w prawej
    kolumnie. Etap 2: udoskonalenie metodą najmniejszych kwadratów na inlierach.
    """
    xs = np.sort(np.asarray(xs, float))
    xmin = float(xs[0])
    u0 = xs - xmin
    dxs = np.arange(dx_range[0], dx_range[1] + 1e-9, 1.0)
    n_dx = len(dxs)
    best = (np.inf, None)

    for P in np.arange(p_range[0], p_range[1], P_STEP):
        u = (u0 % P)[:, None]
        phases = np.arange(0.0, P, 1.0)
        n_ph = len(phases)
        shifts = dxs[0] + np.arange(n_ph + n_dx - 1)
        left2 = _circ(u, phases[None, :], P) ** 2
        right2 = _circ(u, shifts[None, :], P) ** 2
        for j in range(n_dx):
            clip = RESIDUAL_CLIP * dxs[j]
            cost = np.minimum(np.minimum(left2, right2[:, j:j + n_ph]), clip * clip).sum(axis=0)
            i = int(np.argmin(cost))
            if cost[i] < best[0]:
                best = (float(cost[i]), (P, dxs[j], xmin + phases[i]))
    P, dx, x0 = best[1]

    for _ in range(REFINE_ITERS):
        k, c = assign_cells(xs, x0, P, dx)
        ok = np.abs(xs - x0 - c * dx - k * P) < INLIER_FRAC * dx
        if ok.sum() < REFINE_MIN_POINTS or np.ptp(k[ok]) < REFINE_MIN_SPAN:
            break
        A = np.column_stack([np.ones(ok.sum()), k[ok], c[ok]])
        x0, P, dx = [float(v) for v in np.linalg.lstsq(A, xs[ok], rcond=None)[0]]
    return P, dx, x0


def row_centers(xy, groups, d0, cfg: Config):
    """Dla każdej linii zwraca y-owe środki rzędów kropek (zwykle 3 na linię)."""
    centers = []
    for g in groups:
        ys = xy[g, 1]
        rows = split_by_gap(ys, cfg.row_gap_factor * d0)
        centers.append([float(np.median(ys[r])) for r in rows])
    return centers


def estimate_row_spacing(centers, d0, cfg: Config):
    """Mediana odstępów między rzędami w pełnych (3-rzędowych) liniach; fallback: d0."""
    gaps = np.concatenate([np.diff(c) for c in centers if len(c) == 3] or [np.array([])])
    lo, hi = cfg.row_gap_range
    gaps = gaps[(gaps > lo * d0) & (gaps < hi * d0)]
    return float(np.median(gaps)) if len(gaps) else d0


def fit_global_lattice(xy, groups, d_y, cfg: Config):
    """Szacuje wspólne (P, dx) dla całej strony z najdłuższych linii."""
    pool = ([g for g in groups if len(g) >= cfg.min_dots_solid]
            or [g for g in groups if len(g) >= cfg.min_dots_solid_fallback])
    if not pool:
        return FALLBACK_PITCH_RATIO * d_y, d_y  # dx ~ d_y

    p_range = (cfg.cell_pitch_range[0] * d_y, cfg.cell_pitch_range[1] * d_y)
    dx_range = ((1 - cfg.dx_tol_global) * d_y, (1 + cfg.dx_tol_global) * d_y)
    fits = [fit_line(xy[g, 0], p_range, dx_range) for g in pool]
    return (float(np.median([f[0] for f in fits])),
            float(np.median([f[1] for f in fits])))


def fit_each_line(xy, groups, P_g, dx_g, cfg: Config):
    """Dopasowuje (P, dx, x0) osobno dla każdej linii, w wąskim oknie wokół wartości globalnych."""
    p_range = ((1 - cfg.pitch_tol_local) * P_g, (1 + cfg.pitch_tol_local) * P_g)
    dx_range = ((1 - cfg.dx_tol_local) * dx_g, (1 + cfg.dx_tol_local) * dx_g)
    return [fit_line(xy[g, 0], p_range, dx_range) if len(g) else None for g in groups]


def snap_short_lines_to_global_phase(xy, groups, fits, P_g, dx_g, cfg: Config):
    """Krótkie linie mają za mało kropek na własną fazę: przypisuje im fazę wspólną.

    Faza globalna to średnia kołowa faz długich linii. Zwraca nową listę dopasowań.
    """
    angles = [2 * np.pi * (f[2] % f[0]) / f[0]
              for g, f in zip(groups, fits) if f and len(g) >= cfg.min_dots_solid]
    if not angles:
        return fits

    phase_g = float(np.angle(np.mean(np.exp(1j * np.array(angles)))) * P_g / (2 * np.pi))
    snapped = list(fits)
    for i, g in enumerate(groups):
        if len(g) < cfg.min_dots_own_phase:
            m = round((float(xy[g, 0].min()) - phase_g) / P_g)
            snapped[i] = (P_g, dx_g, phase_g + m * P_g)
    return snapped


def build_line(xy, g, top, fit, d_y):
    """Zamienia kropki jednej linii na listę komórek z wzorcem, znakiem i ramką."""
    P, dx, x0 = fit
    xs, ys = xy[g, 0], xy[g, 1]
    k, col, off = track_cells(xs, x0, P, dx)

    # numerujemy komórki od zera, przesuwając początek siatki
    kmin = int(k.min())
    k = k - kmin
    x0 += kmin * P

    # rząd kropki w komórce (0-2), kolumna (0-1) -> indeks 0-5
    row = np.clip(np.round((ys - top) / d_y), 0, 2).astype(int)
    grids = {}
    for ki, ci, ri in zip(k, col, row):
        grids.setdefault(int(ki), [0] * 6)[int(ri + 3 * ci)] = 1

    n = int(k.max()) + 1
    patterns = [tuple(grids.get(i, [0] * 6)) for i in range(n)]
    chars = decode_cells(patterns)

    # lokalny dryf siatki, interpolowany także dla komórek pustych (spacji)
    known = np.unique(k)
    shift = np.interp(np.arange(n), known, [off[k == ki].mean() for ki in known])

    pad = CELL_PAD * d_y
    cells = []
    for i, (pat, ch) in enumerate(zip(patterns, chars)):
        x_left = x0 + i * P + shift[i]
        bbox = (x_left - pad, top - pad, x_left + dx + pad, top + 2 * d_y + pad)
        cells.append(Cell(pat, bbox, ch))
    return cells


def decode_lattice(xy, d0, cfg: Config):
    """Dekoduje wyprostowane kropki do tekstu: linie -> siatka -> komórki -> znaki."""
    groups = [g for g in group_lines(xy, d0, cfg) if len(g) >= cfg.min_dots_in_line]

    # 1. geometria pionowa
    centers = row_centers(xy, groups, d0, cfg)
    d_y = estimate_row_spacing(centers, d0, cfg)
    tops = resolve_line_tops(centers, d_y)

    # 2. geometria pozioma: globalnie, potem per linia, potem korekta krótkich
    P_g, dx_g = fit_global_lattice(xy, groups, d_y, cfg)
    fits = fit_each_line(xy, groups, P_g, dx_g, cfg)
    fits = snap_short_lines_to_global_phase(xy, groups, fits, P_g, dx_g, cfg)

    # 3. budowa komórek i tekstu
    result = Result(d=d_y, cell_pitch_ratio=P_g / d_y)
    for g, top, fit in zip(groups, tops, fits):
        result.lines.append(build_line(xy, g, top, fit, d_y) if fit else [])

    result.text = "\n".join("".join(c.char for c in line).rstrip() for line in result.lines)
    return result