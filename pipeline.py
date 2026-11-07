"""Dekodowanie zdjęcia: ręczny wybór ROI z korekcją perspektywy wewnątrz zaznaczenia, przetwarzanie, wizualizacja."""
import cv2
import numpy as np

from config import Config
from lattice import decode_lattice
from letters import SIGN_LABELS
from vision import detect_dots, estimate_skew, nn_distance, preprocess, rotate_keep_all

_FOLD = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")

BLOCK_PAD_FRAC = 0.03
BLOCK_PAD_MIN = 12.0


def _order_points(pts):
    """Porządkuje 4 punkty narożne w kolejności: TL, TR, BR, BL."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  
    rect[2] = pts[np.argmax(s)]  
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  
    rect[3] = pts[np.argmax(diff)]  
    return rect



def correct_perspective(img, cnt):
    """
    Prostuje nachylenie tekstu, zachowując cały ręcznie zaznaczony ROI.
    Nie przycina obrazu do konturu wykrytego przez morfologię.
    """
    (cx, cy), (w, h), _ = cv2.minAreaRect(cnt)

    # Wyznaczenie kąta nachylenia na podstawie najdłuższej krawędzi
    box = cv2.boxPoints(cv2.minAreaRect(cnt))

    edges = []
    for i in range(4):
        p1 = box[i]
        p2 = box[(i + 1) % 4]

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        length = np.hypot(dx, dy)
        edges.append((length, dx, dy))

    _, dx, dy = max(edges, key=lambda e: e[0])

    angle = np.degrees(np.arctan2(dy, dx))

    # Sprowadzenie kąta do zakresu -45° do 45°
    angle = (angle + 45) % 90 - 45

    # Obrót całego zaznaczonego obrazu
    img_h, img_w = img.shape[:2]
    center = (img_w / 2.0, img_h / 2.0)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])

    new_w = int(np.ceil(img_w * cos + img_h * sin))
    new_h = int(np.ceil(img_h * cos + img_w * sin))

    M[0, 2] += new_w / 2.0 - center[0]
    M[1, 2] += new_h / 2.0 - center[1]

    fill = tuple(
        float(v)
        for v in np.median(img[::8, ::8].reshape(-1, 3), axis=0)
    )

    return cv2.warpAffine(
        img,
        M,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill
    )


def select_roi(img, cfg: Config = None):
    """Ręczny wybór ROI na podglądzie + korekcja perspektywy wewnątrz wycinka."""
    cfg = cfg or Config()
    scale = cfg.preview_width / img.shape[1]
    preview = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    title = "Zaznacz tekst Braille'a i nacisnij ENTER"
    x, y, w, h = [int(v) for v in cv2.selectROI(
        title, preview, showCrosshair=True, fromCenter=False)]
    cv2.destroyWindow(title)
    if w == 0 or h == 0:
        return img

    crop = img[int(y / scale):int((y + h) / scale), int(x / scale):int((x + w) / scale)]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 5
    )

    kernel_w = max(15, int(crop.shape[1] * 0.02))
    closed_lines = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3)))
    block_mask = cv2.morphologyEx(closed_lines, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, int(crop.shape[0] * 0.02))))

    contours, _ = cv2.findContours(block_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        biggest = max(cv2.contourArea(c) for c in contours)
        if biggest > 100:
            block = np.vstack([c for c in contours if cv2.contourArea(c) >= 0.05 * biggest])
            return correct_perspective(crop, block)

    return crop


def process(crop, cfg: Config = None):
    """Obraz (BGR) -> (Result, obraz roboczy, punkty po obrocie)."""
    cfg = cfg or Config()
    work = crop
    s = cfg.max_work_side / max(crop.shape[:2])
    if s < 1:
        work = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    dots = detect_dots(preprocess(work, cfg), cfg)
    if len(dots) < 6:
        raise ValueError(f"Wykryto za mało kropek ({len(dots)}).")
    xy = dots[:, :2]
    d0 = nn_distance(xy)
    angle = estimate_skew(xy, d0, cfg)
    xy_rot = rotate_keep_all(work, xy, angle, warp=False)[1]
    result = decode_lattice(xy_rot, d0, cfg)
    result.angle = angle
    return result, work, xy_rot





def visualize(work, xy_rot, result):
    """Wizualizacja całego obrazu po obrocie, bez obcinania krawędzi."""
    h, w = work.shape[:2]
    angle = result.angle

    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])

    new_w = int(np.ceil(w * cos + h * sin))
    new_h = int(np.ceil(h * cos + w * sin))

    M[0, 2] += new_w / 2.0 - center[0]
    M[1, 2] += new_h / 2.0 - center[1]

    fill = tuple(
        float(v)
        for v in np.median(work[::8, ::8].reshape(-1, 3), axis=0)
    )

    out = cv2.warpAffine(
        work, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill
    )

    # Przesunięcie współrzędnych kropek do nowego płótna
    ones = np.ones((len(xy_rot), 1), dtype=np.float32)
    xy_transformed = np.hstack([xy_rot, ones]) @ M.T

    for x, y in xy_transformed:
        cv2.circle(
            out, (int(round(x)), int(round(y))),
            3, (0, 255, 0), -1
        )

    # Ramki komórek
    for line in result.lines:
        for c in line:
            if not any(c.pattern):
                continue

            x1, y1, x2, y2 = c.bbox

            corners = np.array([
                [x1, y1, 1],
                [x2, y1, 1],
                [x2, y2, 1],
                [x1, y2, 1]
            ], dtype=np.float32) @ M.T

            bx1 = int(round(corners[:, 0].min()))
            by1 = int(round(corners[:, 1].min()))
            bx2 = int(round(corners[:, 0].max()))
            by2 = int(round(corners[:, 1].max()))

            cv2.rectangle(
                out, (bx1, by1), (bx2, by2),
                (255, 0, 0), 2
            )

            label = (c.char or SIGN_LABELS.get(
                c.pattern, ""
            )).translate(_FOLD)

            cv2.putText(
                out, label,
                (bx1, max(12, by1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 0, 0), 1, cv2.LINE_AA
            )

    return out
