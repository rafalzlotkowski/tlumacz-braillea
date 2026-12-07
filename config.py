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

    # --- Dopasowanie siatki: progi liczby kropek (lattice.decode_lattice) ---
    min_dots_in_line: int = 3              # grupy krótsze niż to traktujemy jako szum, nie linię
    min_dots_solid_fallback: int = 8       # próg awaryjny dla dopasowania globalnego, gdy brak długich linii
    min_dots_own_phase: int = 12           # linie krótsze niż to dostają fazę globalną zamiast własnej
    min_dots_solid: int = 25               # linia wiarygodna: używana do dopasowania globalnego i fazy globalnej

    # --- Dopasowanie siatki: tolerancje ---
    row_gap_range: tuple = (0.6, 1.6)      # dopuszczalny odstęp rzędów przy estymacji d_y (* d0)
    dx_tol_global: float = 0.15            # tolerancja dx w pierwszym przebiegu (względem d_y)
    pitch_tol_local: float = 0.03          # tolerancja P przy dopasowaniu per linia (względem P globalnego)
    dx_tol_local: float = 0.10             # tolerancja dx przy dopasowaniu per linia (względem dx globalnego)

    def __post_init__(self):
        if not DEPTH_RANGE[0] <= self.depth_frac <= DEPTH_RANGE[1]:
            raise ValueError(f"depth_frac musi mieścić się w {DEPTH_RANGE}, jest {self.depth_frac}")
        if not (self.min_dots_in_line <= self.min_dots_solid_fallback
                <= self.min_dots_own_phase <= self.min_dots_solid):
            raise ValueError(
                "Progi muszą spełniać: min_dots_in_line <= min_dots_solid_fallback "
                "<= min_dots_own_phase <= min_dots_solid"
            )
        lo, hi = self.row_gap_range
        if not 0 < lo < hi:
            raise ValueError(f"row_gap_range musi spełniać 0 < min < max, jest {self.row_gap_range}")
        for name in ("dx_tol_global", "pitch_tol_local", "dx_tol_local"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} musi mieścić się w (0, 1), jest {getattr(self, name)}")