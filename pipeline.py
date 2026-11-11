"""Wybór fragmentu zdjęcia, dekodowanie i wizualizacja."""
import cv2
import numpy as np

from config import Config
from lattice import decode_lattice
from letters import SIGN_LABELS
from vision import detect_dots, estimate_skew, nn_distance, preprocess, rotate_keep_all

# cv2.putText nie rysuje polskich liter
_FOLD = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def deskew_block(img, cnt):
    """Obraca wycinek tak, by tekst był poziomo."""
    box = cv2.boxPoints(cv2.minAreaRect(cnt))
    ex, ey = max((box[(i + 1) % 4] - box[i] for i in range(4)), key=lambda v: np.hypot(*v))
    angle = (np.degrees(np.arctan2(ey, ex)) + 45) % 90 - 45
    return rotate_keep_all(img, None, angle)[0]


def select_roi(img, cfg: Config = None):
    """Użytkownik zaznacza tekst na podglądzie, potem wycinek jest prostowany."""
    cfg = cfg or Config()
    scale = cfg.preview_width / img.shape[1]
    preview = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    title = "Zaznacz tekst Braille'a i nacisnij ENTER"
    x, y, w, h = [int(v) for v in cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)]
    cv2.destroyWindow(title)
    if w == 0 or h == 0:
        return img

    crop = img[int(y / scale):int((y + h) / scale), int(x / scale):int((x + w) / scale)]
    blurred = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 5)

    def rect(kw, kh):
        return cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))

    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, rect(max(15, int(crop.shape[1] * 0.02)), 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, rect(15, int(crop.shape[0] * 0.02)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    if areas and max(areas) > 100:
        return deskew_block(crop, np.vstack([c for c, a in zip(contours, areas) if a >= 0.05 * max(areas)]))
    return crop


def process(crop, cfg: Config = None):
    """Zwraca (wynik, obraz roboczy, kropki po obrocie, maska)."""
    cfg = cfg or Config()
    work = crop
    s = cfg.max_work_side / max(crop.shape[:2])
    if s < 1:
        work = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    mask = preprocess(work, cfg)
    dots = detect_dots(mask, cfg)
    if len(dots) < 6:
        raise ValueError(f"Wykryto za mało kropek ({len(dots)}).")
    xy = dots[:, :2]
    d0 = nn_distance(xy)
    angle = estimate_skew(xy, d0, cfg)
    xy_rot = rotate_keep_all(work, xy, angle, warp=False)[1]
    result = decode_lattice(xy_rot, d0, cfg)
    result.angle = angle
    return result, work, xy_rot, mask


def visualize(work, xy_rot, result):
    """Rysuje kropki i ramki komórek na obróconym obrazie (współrzędne są już po obrocie)."""
    out = rotate_keep_all(work, None, result.angle)[0]
    for x, y in xy_rot:
        cv2.circle(out, (int(round(x)), int(round(y))), 3, (0, 255, 0), -1)

    for line in result.lines:
        for c in line:
            if not any(c.pattern):
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in c.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
            label = (c.char or SIGN_LABELS.get(c.pattern, "")).translate(_FOLD)
            cv2.putText(out, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 0, 0), 1, cv2.LINE_AA)
    return out