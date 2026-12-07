"""Segmentacja kropek Braille'a, szacowanie pochylenia i obroty obrazu/punktów."""

import cv2
import numpy as np
from scipy.spatial import KDTree

from config import Config

# percentyl jasności uznawany za "rdzeń" kropki (najciemniejsze piksele)
_CORE_PERCENTILE = 2
# blok o mniejszej liczbie pikseli nie ma wiarygodnego percentyla, więc dostaje wartość globalną
_MIN_BLOCK_PX = 2000

# --- preprocess: rozmiary skalowane do wielkości obrazu (ułamek sqrt(wysokość * szerokość)) ---
_PAD_FRAC, _PAD_MIN_PX = 0.02, 10        # margines odbiciowy wokół obrazu
_BLUR_FRAC, _BLUR_MIN_PX = 0.012, 3      # jądro wygładzające po wyrównaniu tła
_CLOSE_FRAC, _CLOSE_MIN_PX = 0.004, 2    # jądro domknięcia morfologicznego maski
_BG_MIN_SIDE_PX = 200                    # mniejsze obrazy nie są zmniejszane przy estymacji tła
_MAD_TO_SIGMA = 1.4826                   # przelicznik MAD na odchylenie std. dla rozkładu normalnego

# --- detect_dots: kształt i wielkość kropek ---
_MIN_CONTOUR_AREA = 4        # kontury mniejsze (px^2) to pojedyncze piksele szumu
_ROUND_CIRC_MIN = 0.7        # kołowość konturu uznawanego za "pojedynczą kropkę" przy szacowaniu pola wzorcowego
# (max pole pojedynczej kropki w krotności pola wzorcowego, min kołowość, max kołowość):
_DOT_LIMITS_SPLIT = (1.7, 0.4, 1.3)           # gdy zlane plamy są rozdzielane: ścisłe kryteria
_DOT_LIMITS_NO_SPLIT = (4.0, 0.2, np.inf)     # gdy nie: luźne, żeby zlane plamy liczyły się jako jedna kropka
_SPLIT_K_RANGE = (2, 4)      # rozdzielamy tylko plamy odpowiadające 2-4 kropkom (większe odrzucamy)

# --- nn_distance ---
_NN_TRIM_PERCENTILE = 80     # odległości powyżej tego percentyla (kropki osamotnione, odstające) są pomijane
_NN_FALLBACK_PX = 20.0       # wartość awaryjna dla < 3 punktów


def _local_core_map(flat, blocks):
    """Mapa jasności rdzenia kropek liczona osobno w blokach i wygładzona do rozmiaru obrazu."""
    h, w = flat.shape
    gx, gy = blocks
    # dla pionowego wycinka zamieniamy osie siatki, żeby bloki były mniej więcej kwadratowe
    if h > w:
        gx, gy = gy, gx
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    # co drugi piksel wystarcza do percentyla 2%, a daje czterokrotnie mniej danych
    global_core = float(np.percentile(flat[::2, ::2], _CORE_PERCENTILE))
    grid = np.empty((gy, gx), np.float32)
    for j in range(gy):
        for i in range(gx):
            block = flat[ys[j]:ys[j + 1]:2, xs[i]:xs[i + 1]:2]
            grid[j, i] = np.percentile(block, _CORE_PERCENTILE) if block.size >= _MIN_BLOCK_PX else global_core
    # interpolacja liniowa, żeby próg zmieniał się płynnie, bez skoków na granicach bloków
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)


def preprocess(image, cfg: Config):
    """Wyrównuje nierównomierne oświetlenie i zwraca binarną maskę kropek."""
    h, w = image.shape[:2]

    # margines odbiciowy ogranicza efekty brzegowe podczas rozmywania tła i odgładzania
    pad_px = max(_PAD_MIN_PX, int(np.sqrt(h * w) * _PAD_FRAC))
    padded_image = cv2.copyMakeBorder(image, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_REFLECT_101)
    ph, pw = padded_image.shape[:2]

    base = np.sqrt(ph * pw)
    # nieparzysty rozmiar jądra wygładzającego i rozmiar domknięcia morfologicznego skalowane do obrazu
    blur_sz = max(int(base * _BLUR_FRAC), _BLUR_MIN_PX)
    blur_sz += 1 - blur_sz % 2
    morph_sz = max(_CLOSE_MIN_PX, int(base * _CLOSE_FRAC))

    gray = cv2.cvtColor(padded_image, cv2.COLOR_BGR2GRAY)
    s = cfg.bg_downscale if min(ph, pw) >= _BG_MIN_SIDE_PX else 1.0
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    small = cv2.GaussianBlur(small, (0, 0), base * cfg.bg_sigma_frac * s)
    background = cv2.resize(small, (pw, ph), interpolation=cv2.INTER_LINEAR) if s < 1 else small

    # dzielimy jasność przez estymowane tło, aby wyrównać cienie i nierówne oświetlenie
    background = np.clip(background.astype(np.float32), 1.0, 255.0)
    flat = cv2.divide(gray.astype(np.float32), background, scale=255.0)
    flat = cv2.GaussianBlur(flat, (blur_sz, blur_sz), 0)

    # globalny próg szumu (z MAD) działa jak dolna granica: poniżej tego kontrastu nic nie jest kropką
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med))) * _MAD_TO_SIGMA
    noise_thr = med - max(cfg.noise_min_depth, cfg.noise_mad_factor * mad)

    # głębokość rdzenia kropek liczymy lokalnie (na obrazie bez marginesu), więc słabo
    # kontrastowa część zdjęcia nie jest oceniana względem najciemniejszej części
    inner = flat[pad_px:ph - pad_px, pad_px:pw - pad_px]
    core_map = _local_core_map(inner, cfg.thr_blocks)
    core_map = cv2.copyMakeBorder(core_map, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_REPLICATE)
    half_thr = med - cfg.depth_frac * (med - core_map)

    mask = (flat < np.minimum(noise_thr, half_thr)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((morph_sz, morph_sz), np.uint8))
    return mask[pad_px:ph - pad_px, pad_px:pw - pad_px]


def _centroid(cnt):
    """Zwraca środek ciężkości `(cx, cy)` konturu lub `None` dla konturu o zerowym momencie."""
    m = cv2.moments(cnt)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] > 0 else None


def _split_blob(cnt, k):
    """Dzieli zlaną plamę na `k` kropek metodą k-średnich po jej pikselach."""
    x, y, w, h = cv2.boundingRect(cnt)
    blob = np.zeros((h, w), np.uint8)
    cv2.drawContours(blob, [cnt], -1, 255, -1, offset=(-x, -y))
    py, px = np.nonzero(blob)
    pts = np.column_stack([px, py]).astype(np.float32)
    if len(pts) < k:
        return []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
    _, _, centers = cv2.kmeans(pts, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    return [(cx + x, cy + y) for cx, cy in centers]


def detect_dots(mask, cfg: Config):
    """Wykrywa środki i pola kropek z maski; zwraca tablicę `(N, 3)` o kolumnach `(x, y, pole)`."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    info = []
    for cnt in contours:
        area, perim = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
        if area >= _MIN_CONTOUR_AREA and perim > 0:
            # wskaźnik kołowości: 1.0 dla idealnego koła, mniejszy dla wydłużonych/zlewających się plam
            circ = 4 * np.pi * area / perim ** 2
            info.append((cnt, area, circ))
    if not info:
        return np.empty((0, 3))

    # typowe pole pojedynczej kropki szacujemy z konturów zbliżonych do koła
    round_areas = [a for _, a, c in info if c > _ROUND_CIRC_MIN]
    ref = float(np.median(round_areas or [a for _, a, _ in info]))

    max_single, circ_lo, circ_hi = _DOT_LIMITS_SPLIT if cfg.split_blobs else _DOT_LIMITS_NO_SPLIT
    dots = []
    for cnt, area, circ in info:
        if area < cfg.min_area_ratio * ref:
            continue
        if area <= max_single * ref:
            c = _centroid(cnt) if circ_lo <= circ <= circ_hi else None
            if c:
                dots.append([*c, area])
        elif cfg.split_blobs:
            # rozdzielamy tylko plamy odpowiadające kilku kropkom (_SPLIT_K_RANGE)
            k = int(round(area / ref))
            if _SPLIT_K_RANGE[0] <= k <= _SPLIT_K_RANGE[1]:
                dots += [[cx, cy, area / k] for cx, cy in _split_blob(cnt, k)]
    return np.array(dots) if dots else np.empty((0, 3))


def nn_distance(xy):
    """Zwraca typową odległość do najbliższego sąsiada (mediana, bez odstających wartości)."""
    if len(xy) < 3:
        return _NN_FALLBACK_PX
    # k=2, ponieważ pierwszy najbliższy sąsiad każdego punktu to on sam (odległość 0)
    nn = KDTree(xy).query(xy, k=2)[0][:, 1]
    trimmed = nn[nn <= np.percentile(nn, _NN_TRIM_PERCENTILE)]
    return float(np.median(trimmed if len(trimmed) else nn))


def _row_score(xy, angle_deg, bin_w):
    """Ocenia, jak wyraźnie punkty układają się w poziome rzędy po obrocie o `angle_deg`."""
    a = np.radians(angle_deg)
    # nowa współrzędna y po obrocie punktu (x, y) o kąt `a`
    y = -np.sin(a) * xy[:, 0] + np.cos(a) * xy[:, 1]
    bins = np.floor((y - y.min()) / bin_w).astype(int)
    # suma kwadratów liczebności pasów premiuje skupianie kropek w tych samych rzędach
    return float(np.sum(np.bincount(bins).astype(float) ** 2))


def estimate_skew(xy, d, cfg: Config):
    """Szacuje kąt obrotu (w stopniach dla `cv2.getRotationMatrix2D`), który wyrówna rzędy."""
    bin_w = d / 3.0
    best = 0.0
    # przeszukiwanie zgrubne co 1° i dwukrotne zawężenie wokół najlepszego wyniku
    for half, step in ((cfg.max_skew_deg, 1.0), (1.0, 0.1), (0.1, 0.02)):
        angles = np.arange(best - half, best + half + 1e-9, step)
        best = float(angles[int(np.argmax([_row_score(xy, a, bin_w) for a in angles]))])
    return best


def rotate_keep_all(image, xy, angle, warp=True):
    """Obraca obraz z powiększeniem płótna bez przycinania i transformuje punkty `xy`.

    Gdy `warp=False`, pomija obrót pikseli obrazu i zwraca `rotated=None`.
    """
    h, w = image.shape[:2]
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle, 1.0)
    # nowe wymiary płótna obejmują cały obrócony prostokąt obrazu
    nw = int(np.ceil(h * abs(M[0, 1]) + w * abs(M[0, 0])))
    nh = int(np.ceil(h * abs(M[0, 0]) + w * abs(M[0, 1])))
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    rotated = None
    if warp:
        # kolor tła do wypełnienia rogów bierzemy z rzadkiego próbkowania obrazu
        fill = tuple(float(v) for v in np.median(image[::8, ::8].reshape(-1, 3), axis=0))
        rotated = cv2.warpAffine(
            image, M, (nw, nh), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=fill
        )
    pts = None
    if xy is not None and len(xy):
        pts = cv2.transform(xy.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
    return rotated, pts