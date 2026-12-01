"""Konfiguracja parametrów detekcji i dekodowania Braille'a."""

from dataclasses import dataclass

# dopuszczalny zakres głębokości progu (współdzielony z API i CLI)
DEPTH_RANGE = (0.2, 0.8)


@dataclass(frozen=True)
class Config:
    """Parametry przetwarzania obrazu, segmentacji kropek i rekonstrukcji siatki."""

    # --- Progowanie i filtracja szumu ---
    depth_frac: float = 0.63               # próg kropek między tłem a rdzeniem; mniej = luźniej, więcej = ostrzej
    thr_blocks: tuple = (6, 3)             # siatka bloków (kolumny, wiersze) do lokalnego obliczania progu adaptacyjnego
    noise_mad_factor: float = 4.0          # mnożnik odchylenia MAD (Median Absolute Deviation) odcinający szum tła
    noise_min_depth: float = 8.0           # minimalna bezwzględna głębokość/kontrast piksela, by nie uznać go za szum

    # --- Przygotowanie i estymacja tła ---
    max_work_side: int = 4096              # maksymalny dłuższy bok obrazu roboczego (px); większe są skalowane w dół
    bg_downscale: float = 0.25             # skala zmniejszania przy estymacji tła (< 1.0 przyspiesza kosztem dokładności)
    bg_sigma_frac: float = 0.08            # sigma rozmycia tła jako ułamek sqrt(wysokość * szerokość)

    # --- Segmentacja kropek ---
    split_blobs: bool = True               # rozdzielaj zlane kropki (np. za pomocą watershed / transformaty odległościowej)
    min_dots: int = 6                      # minimalna liczba wykrytych kropek wymagana do uruchomienia dekodowania
    min_area_ratio: float = 0.35           # minimalny stosunek pola konturu do typowej kropki (poniżej = szum)

    # --- Rekonstrukcja geometrii i siatki Braille'a ---
    max_skew_deg: float = 25               # maksymalne dopuszczalne pochylenie linii tekstu (w stopniach)
    cell_pitch_range: tuple = (2.2, 3.8)   # dopuszczalny rozstaw komórek P jako wielokrotność odstępu pionowego d_y
    line_gap_factor: float = 1.21          # próg pionowej przerwy między liniami tekstu (* d0)
    row_gap_factor: float = 0.34           # próg pionowej przerwy między rzędami kropek wewnątrz linii (* d0)

    def __post_init__(self):
        if not DEPTH_RANGE[0] <= self.depth_frac <= DEPTH_RANGE[1]:
            raise ValueError(f"depth_frac musi mieścić się w {DEPTH_RANGE}, jest {self.depth_frac}")
