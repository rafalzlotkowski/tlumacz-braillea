"""Wybór fragmentu zdjęcia, dekodowanie i wizualizacja."""

import cv2


from config import Config
from lattice import decode_lattice
from letters import SIGN_LABELS
from vision import detect_dots, estimate_skew, nn_distance, preprocess, rotate_keep_all

# czcionka OpenCV nie obsługuje polskich znaków diakrytycznych, więc mapujemy je na ASCII
_FOLD = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def process(crop, cfg: Config = None):
    """Przetwarza wycinek i zwraca `(result, work, xy_rot, mask)`."""
    cfg = cfg or Config()
    work = crop
    s = cfg.max_work_side / max(crop.shape[:2])
    if s < 1:
        work = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    mask = preprocess(work, cfg)
    dots = detect_dots(mask, cfg)
    if len(dots) < cfg.min_dots:
        raise ValueError(f"Wykryto za mało kropek ({len(dots)}).")
    xy = dots[:, :2]
    d0 = nn_distance(xy)
    angle = estimate_skew(xy, d0, cfg)
    # warp=False: na tym etapie obracamy tylko punkty `xy`; obraz obrócimy dopiero przy wizualizacji
    xy_rot = rotate_keep_all(work, xy, angle, warp=False)[1]
    result = decode_lattice(xy_rot, d0, cfg)
    result.angle = angle
    return result, work, xy_rot, mask


def visualize(work, xy_rot, result):
    """Rysuje wykryte kropki, ramki komórek i etykiety znaków na wyprostowanym obrazie."""
    out = rotate_keep_all(work, None, result.angle)[0]
    for x, y in xy_rot:
        cv2.circle(out, (int(round(x)), int(round(y))), 3, (0, 255, 0), -1)

    for line in result.lines:
        for c in line:
            # pomijamy puste komórki (spacje), aby nie zaśmiecać podglądu
            if not any(c.pattern):
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in c.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
            # dla znaków sterujących (`c.char == ""`) pokazujemy etykietę z `SIGN_LABELS` (np. ^, #)
            label = (c.char or SIGN_LABELS.get(c.pattern, "")).translate(_FOLD)
            cv2.putText(
                out, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 0, 0), 1, cv2.LINE_AA
            )
    return out