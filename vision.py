import cv2
import numpy as np
from scipy.spatial import KDTree

from config import Config


def preprocess(image, cfg: Config):
    """Wyrównuje oświetlenie i zwraca maskę kropek."""
    h, w = image.shape[:2]

    pad_px = max(10, int(np.sqrt(h * w) * 0.02))
    padded_image = cv2.copyMakeBorder(image, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_REFLECT_101)
    ph, pw = padded_image.shape[:2]

    base = np.sqrt(ph * pw)
    blur_sz = max(int(base * 0.012), 3)
    blur_sz += 1 - blur_sz % 2
    morph_sz = max(2, int(base * 0.004))

    gray = cv2.cvtColor(padded_image, cv2.COLOR_BGR2GRAY)
    s = cfg.bg_downscale if min(ph, pw) >= 200 else 1.0
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    small = cv2.GaussianBlur(small, (0, 0), base * 0.08 * s)
    background = cv2.resize(small, (pw, ph), interpolation=cv2.INTER_LINEAR) if s < 1 else small

    background = np.clip(background.astype(np.float32), 1.0, 255.0)
    flat = cv2.divide(gray.astype(np.float32), background, scale=255.0)
    flat = cv2.GaussianBlur(flat, (blur_sz, blur_sz), 0)

    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med))) * 1.4826
    noise_thr = med - max(8.0, 4.0 * mad)
    core = float(np.percentile(flat, 2))
    half_thr = med - cfg.depth_frac * (med - core)

    mask = (flat < min(noise_thr, half_thr)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((morph_sz, morph_sz), np.uint8))
    return mask[pad_px:ph - pad_px, pad_px:pw - pad_px]


def _centroid(cnt):
    m = cv2.moments(cnt)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] > 0 else None


def _split_blob(cnt, k):
    """Dzieli zlaną plamę na k kropek (k-średnie na jej pikselach)."""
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
    """Zwraca tablicę (N, 3): x, y i pole kropki. Zlane kropki są rozdzielane."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    info = []
    for cnt in contours:
        area, perim = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
        if area >= 4 and perim > 0:
            info.append((cnt, area, 4 * np.pi * area / perim ** 2))
    if not info:
        return np.empty((0, 3))

    round_areas = [a for _, a, c in info if c > 0.7]
    ref = float(np.median(round_areas or [a for _, a, _ in info]))

    # górny próg pola pojedynczej kropki (jako wielokrotność typowej) i dopuszczalna kolistość
    max_single, circ_lo, circ_hi = (1.7, 0.4, 1.3) if cfg.split_blobs else (4.0, 0.2, np.inf)
    dots = []
    for cnt, area, circ in info:
        if area < 0.35 * ref:
            continue
        if area <= max_single * ref:
            c = _centroid(cnt) if circ_lo <= circ <= circ_hi else None
            if c:
                dots.append([*c, area])
        elif cfg.split_blobs:
            k = int(round(area / ref))
            if 2 <= k <= 8 and area <= 15 * ref:
                dots += [[cx, cy, area / k] for cx, cy in _split_blob(cnt, k)]
    return np.array(dots) if dots else np.empty((0, 3))


def nn_distance(xy):
    """Typowa odległość do najbliższego sąsiada (mediana bez górnych 20%)."""
    if len(xy) < 3:
        return 20.0
    nn = KDTree(xy).query(xy, k=2)[0][:, 1]
    trimmed = nn[nn <= np.percentile(nn, 80)]
    return float(np.median(trimmed if len(trimmed) else nn))


def _row_score(xy, angle_deg, bin_w):
    a = np.radians(angle_deg)
    y = -np.sin(a) * xy[:, 0] + np.cos(a) * xy[:, 1]
    bins = np.floor((y - y.min()) / bin_w).astype(int)
    return float(np.sum(np.bincount(bins).astype(float) ** 2))


def estimate_skew(xy, d, cfg: Config):
    """Kąt (w stopniach) dla cv2.getRotationMatrix2D, który wyprostuje rzędy kropek."""
    bin_w = d / 3.0
    best = 0.0
    # trzy przejścia, coraz drobniej: (połowa zakresu, krok)
    for half, step in ((cfg.max_skew_deg, 1.0), (1.0, 0.1), (0.1, 0.02)):
        angles = np.arange(best - half, best + half + 1e-9, step)
        best = float(angles[int(np.argmax([_row_score(xy, a, bin_w) for a in angles]))])
    return best


def rotate_keep_all(image, xy, angle, warp=True):
    """Obraca obraz z powiększeniem płótna, żeby nic nie wypadło, i przesuwa punkty xy (mogą być None).
    warp=False pomija obrót samego obrazu."""
    h, w = image.shape[:2]
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle, 1.0)
    nw = int(np.ceil(h * abs(M[0, 1]) + w * abs(M[0, 0])))
    nh = int(np.ceil(h * abs(M[0, 0]) + w * abs(M[0, 1])))
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    rotated = None
    if warp:
        fill = tuple(float(v) for v in np.median(image[::8, ::8].reshape(-1, 3), axis=0))
        rotated = cv2.warpAffine(image, M, (nw, nh), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    pts = None
    if xy is not None and len(xy):   
        pts = cv2.transform(xy.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
    return rotated, pts