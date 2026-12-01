"""CLI do uruchamiania dekodera polskiego Braille'a na obrazach."""

import argparse
import sys

import cv2

from config import Config
from pipeline import process, visualize


def dots_of(pattern):
    """Zamienia 6-elementowy wzorzec komórki na numery kropek 1-6 ('_' dla pustej)."""
    return "".join(str(i + 1) for i, v in enumerate(pattern) if v) or "_"


def main():
    defaults = Config()
    ap = argparse.ArgumentParser(description="Dekoder polskiego Braille'a ze zdjęcia")
    ap.add_argument("image", help="ścieżka do zdjęcia")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="ROI w pikselach oryginału (pomija okno wyboru)")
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

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Nie można wczytać obrazu: {args.image}")

    if args.roi:
        x, y, w, h = args.roi
        crop = img[y:y + h, x:x + w]
    else:
        crop = img

    try:
        result, work, xy, mask = process(crop, cfg)
    except ValueError as e:
        sys.exit(str(e))

    print(f"Kąt prostowania: {result.angle:.2f}°")
    print(f"Rozstaw kropek: {result.d:.2f} px, stosunek komórka/kropka: "
          f"{result.cell_pitch_ratio:.2f} (standard ~2.4)")
    print(f"Linii: {len(result.lines)}, komórek: {sum(len(l) for l in result.lines)}")
    print(f"\nZdekodowany tekst:\n{result.text}\n")

    if args.debug:
        print(f"Wykryte kropki: {len(xy)}  (kąt {result.angle:.2f}°)")
        for i, line in enumerate(result.lines):
            print(f"linia {i}: {len(line)} komórek, " + " ".join(dots_of(c.pattern) for c in line))
        # nazwa maski bazuje na ścieżce zapisu lub domyślnym debug.png
        base = (args.save or "debug.png").rsplit(".", 1)[0]
        cv2.imwrite(base + "_mask.png", mask)
        print(f"Zapisano maskę: {base}_mask.png")

    vis = visualize(work, xy, result)
    if args.save:
        cv2.imwrite(args.save, vis)
        print(f"Zapisano: {args.save}")
        return

    win = "Wykryte znaki Braille'a (po wyprostowaniu)"
    vh, vw = vis.shape[:2]
    # dopasowujemy podgląd do maksymalnego rozmiaru okna, nie powiększając małych obrazów
    scale = min(1200 / vw, 800 / vh, 1.0)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()