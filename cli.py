"""CLI do uruchamiania dekodera polskiego Braille'a na obrazach."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from config import Config
from pipeline import process, visualize

# maksymalny rozmiar okna podglądu (px); mniejsze obrazy nie są powiększane
PREVIEW_MAX = (1200, 800)


def dots_of(pattern):
    """Zamienia 6-elementowy wzorzec komórki na numery kropek 1-6 ('_' dla pustej)."""
    return "".join(str(i + 1) for i, v in enumerate(pattern) if v) or "_"


def read_image(path):
    """Wczytuje obraz; zwraca None, gdy plik nie istnieje lub nie jest obrazem.
    """
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path, img):
    """Zapisuje obraz (format wg rozszerzenia, domyślnie PNG); zwraca True, gdy się udało.
    Z tego samego powodu co w read_image omijamy cv2.imwrite.
    """
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True


def crop_roi(img, roi):
    """Wycina fragment obrazu (x, y, w, h w pikselach oryginału); ValueError, gdy wykracza poza obraz."""
    x, y, w, h = roi
    ih, iw = img.shape[:2]
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > iw or y + h > ih:
        raise ValueError(
            f"ROI {x} {y} {w} {h} wykracza poza obraz {iw}x{ih} px "
            "(wymagane: x,y >= 0, w,h > 0, x+w <= szerokość, y+h <= wysokość)."
        )
    return img[y:y + h, x:x + w]


def select_roi(img):
    """Pokazuje okno do zaznaczenia fragmentu myszą; zwraca (x, y, w, h) w pikselach oryginału.
    Duże zdjęcia są w oknie zmniejszane , a wynik przeliczany z powrotem.
    Zwraca None, gdy użytkownik anulował wybór.
    """
    ih, iw = img.shape[:2]
    scale = min(PREVIEW_MAX[0] / iw, PREVIEW_MAX[1] / ih, 1.0)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    win = "Zaznacz fragment z Braille'em, potem ENTER (Esc = anuluj)"
    try:
        x, y, w, h = cv2.selectROI(win, small, showCrosshair=False)
    except cv2.error:
        raise ValueError("Nie można otworzyć okna wyboru. Użyj --roi X Y W H.")
    finally:
        cv2.destroyAllWindows()
    if w <= 0 or h <= 0:
        return None
    x0, y0 = round(x / scale), round(y / scale)
    x1, y1 = min(iw, round((x + w) / scale)), min(ih, round((y + h) / scale))
    return x0, y0, x1 - x0, y1 - y0


def mask_path_for(save):
    """Ścieżka zapisu maski: obok pliku z --save albo debug_mask.png w bieżącym katalogu."""
    base = Path(save).with_suffix("") if save else Path("debug")
    return base.with_name(base.name + "_mask.png")


def main():
    defaults = Config()
    ap = argparse.ArgumentParser(description="Dekoder polskiego Braille'a ze zdjęcia")
    ap.add_argument("image", help="ścieżka do zdjęcia")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="analizuj tylko fragment zdjęcia: x y szerokość wysokość (px oryginału)")
    ap.add_argument("--select", action="store_true",
                    help="otwórz okno i zaznacz fragment myszą (zamiast --roi)")
    ap.add_argument("--save", help="zapisz wizualizację do pliku zamiast pokazywać okno")
    ap.add_argument("--debug", action="store_true",
                    help="wypisz każdą komórkę jako numery punktów i zapisz maskę")
    ap.add_argument("--split", action=argparse.BooleanOptionalAction, default=defaults.split_blobs,
                    help="rozdzielaj zlane plamy (domyślnie: %(default)s)")
    ap.add_argument("--depth", type=float, default=defaults.depth_frac,
                    help="głębokość progu 0.2-0.8 (mniej = luźniej, więcej = ostrzej)")
    args = ap.parse_args()

    try:
        cfg = Config(depth_frac=args.depth, split_blobs=args.split)
    except ValueError as e:
        sys.exit(str(e))

    img = read_image(args.image)
    if img is None:
        sys.exit(f"Nie można wczytać obrazu: {args.image}")

    if args.roi and args.select:
        sys.exit("Użyj albo --roi, albo --select, nie obu naraz.")

    try:
        if args.select:
            roi = select_roi(img)
            if roi is None:
                sys.exit("Anulowano wybór fragmentu.")
            print(f"Wybrane ROI: --roi {' '.join(map(str, roi))}")
            img = crop_roi(img, roi)
        elif args.roi:
            img = crop_roi(img, args.roi)
    except ValueError as e:
        sys.exit(str(e))

    # ValueError = złe dane 
    try:
        result, work, xy, mask = process(img, cfg)
    except ValueError as e:
        sys.exit(str(e))
    except cv2.error:
        sys.exit("Nie udało się przetworzyć obrazu.")

    print(f"Kąt prostowania: {result.angle:.2f}°")
    print(f"Rozstaw kropek: {result.d:.2f} px, stosunek komórka/kropka: "
          f"{result.cell_pitch_ratio:.2f} (standard ~2.4)")
    print(f"Linii: {len(result.lines)}, komórek: {sum(len(l) for l in result.lines)}")
    print(f"\nZdekodowany tekst:\n{result.text}\n")

    if args.debug:
        print(f"Wykryte kropki: {len(xy)}  (kąt {result.angle:.2f}°)")
        for i, line in enumerate(result.lines):
            print(f"linia {i}: {len(line)} komórek, " + " ".join(dots_of(c.pattern) for c in line))
        mask_file = mask_path_for(args.save)
        if write_image(mask_file, mask):
            print(f"Zapisano maskę: {mask_file}")
        else:
            print(f"Nie udało się zapisać maski: {mask_file}", file=sys.stderr)

    vis = visualize(work, xy, result)
    if args.save:
        if not write_image(args.save, vis):
            sys.exit(f"Nie udało się zapisać: {args.save}")
        print(f"Zapisano: {args.save}")
        return

    win = "Wykryte znaki Braille'a (po wyprostowaniu)"
    vh, vw = vis.shape[:2]
    scale = min(PREVIEW_MAX[0] / vw, PREVIEW_MAX[1] / vh, 1.0)
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.imshow(win, cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        sys.exit("Nie można otworzyć okna podglądu. Użyj opcji --save plik.png.")


if __name__ == "__main__":
    main()