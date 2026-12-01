"""Konwersja polskiego tekstu na Braille'a, łamanie na linie i strony oraz eksport do PEF."""

import uuid
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from letters import BRAILLE_DICT, BRAILLE_DIGITS, CAPITAL_SIGN, NUMBER_SIGN

# odwrócenie mapowania z letters.py (wzór -> znak) na kierunek znak -> wzór
CHAR_TO_CELL = {ch: pat for pat, ch in BRAILLE_DICT.items()}
# cyfry w Braille'u odpowiadają wzorcom liter a-j
DIGIT_TO_CELL = {d: CHAR_TO_CELL[letter] for letter, d in BRAILLE_DIGITS.items()}
BLANK = CHAR_TO_CELL[" "]
HYPHEN = CHAR_TO_CELL["-"]

# ujednolicenie znaków typograficznych do zestawu obsługiwanego przez tabelę
_NORMALIZE = str.maketrans({
    "–": "-",
    "—": "-",
    "‐": "-",
    "‑": "-",
    "“": "„",
    "«": "„",
    "»": "”",
    "…": "...",
    "\u00a0": " ",
    "\t": " ",
})


def _code(c):
    """Przelicza wzorzec komórki (6 wartości 0/1) na offset znaku Unicode Braille'a."""
    return sum(v << i for i, v in enumerate(c))


def _normalize(text):
    """Normalizuje znaki końca linii oraz wybrane znaki typograficzne i spacje."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out, prev = [], " "
    for ch in text:
        # prosty cudzysłów traktujemy jako otwierający po białym znaku lub nawiasach (, [
        if ch == '"':
            ch = "„" if prev in " \n([" else "”"
        out.append(ch)
        prev = ch
    return "".join(out).translate(_NORMALIZE)


def encode_word(word):
    """Koduje pojedyncze słowo na listę komórek Braille'a.

    Zwraca krotkę `(cells, unknown)`, gdzie `unknown` zawiera znaki pominięte
    z powodu braku w tabeli.
    """
    letters = [c for c in word if c.isalpha()]
    # co najmniej dwie wielkie litery w słowie oznaczamy podwójnym znakiem wielkości
    all_caps = len(letters) >= 2 and all(c.isupper() for c in letters)
    cells, unknown = [], []
    number = caps_done = False
    for ch in word:
        if ch in DIGIT_TO_CELL:
            # znak liczby wstawiamy tylko przed pierwszą cyfrą bieżącego ciągu
            if not number:
                cells.append(NUMBER_SIGN)
                number = True
            cells.append(DIGIT_TO_CELL[ch])
            continue
        low = ch.lower()
        if low not in CHAR_TO_CELL or low == " ":
            unknown.append(ch)
            continue
        # przecinek i kropka mogą występować wewnątrz zapisu liczby (np. 3,14)
        if ch not in ",.":
            number = False
        if ch.isupper():
            if not all_caps:
                cells.append(CAPITAL_SIGN)
            elif not caps_done:
                cells += [CAPITAL_SIGN, CAPITAL_SIGN]
                caps_done = True
        cells.append(CHAR_TO_CELL[low])
    return cells, unknown


def _wrap(words, width):
    """Łamie zakodowane słowa na linie o maksymalnej szerokości `width` komórek."""
    lines, cur = [], []
    for w in words:
        # słowa dłuższe niż szerokość linii dzielimy z łącznikiem na końcu fragmentu
        while len(w) > width:
            if cur:
                lines.append(cur)
                cur = []
            lines.append(w[:width - 1] + [HYPHEN])
            w = w[width - 1:]
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = []
        cur = cur + [BLANK] + w if cur else list(w)
    if cur:
        lines.append(cur)
    return lines


def _pages(lines, rows):
    """Dzieli linie na strony po maksymalnie `rows` wierszy; pusty tekst daje jedną pustą stronę."""
    return [lines[i:i + rows] for i in range(0, len(lines), rows)] or [[]]


@dataclass
class Braille:
    """Przechowuje zakodowane linie Braille'a, listę pominiętych znaków i szerokość linii."""

    lines: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    width: int = 32

    @staticmethod
    def _row(line):
        return "".join(chr(0x2800 + _code(c)) for c in line)

    def unicode(self):
        """Zwraca tekst w postaci znaków Unicode Braille'a (U+2800..U+283F)."""
        return "\n".join(self._row(line) for line in self.lines)

    def pef(self, rows=25, title="Braille"):
        """Generuje dokument XML w formacie PEF (Portable Embosser Format / DAISY)."""
        pages = "".join(
            "<page>" + "".join(f"<row>{self._row(line)}</row>" for line in page) + "</page>"
            for page in _pages(self.lines, rows)
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<pef xmlns="http://www.daisy.org/ns/2008/pef" version="2008-1"><head>'
            '<meta xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:format>application/x-pef+xml</dc:format>'
            f'<dc:identifier>urn:uuid:{uuid.uuid4()}</dc:identifier>'
            f'<dc:title>{escape(title)}</dc:title><dc:language>pl</dc:language></meta></head>'
            f'<body><volume cols="{self.width}" rows="{rows}" rowgap="0" duplex="false">'
            f'<section>{pages}</section></volume></body></pef>'
        )


def encode_text(text, width=32):
    """Zamienia tekst na obiekt `Braille` z zachowaniem akapitów i szerokości `width`."""
    if width < 2:
        raise ValueError("Szerokość linii musi wynosić co najmniej 2 komórki.")
    lines, skipped = [], []
    # każdy akapit łamiemy osobno, aby zachować podziały na linie/akapity
    for para in _normalize(text).split("\n"):
        words = []
        for w in para.split():
            cells, unknown = encode_word(w)
            # zachowujemy kolejność występowania pominiętych znaków bez duplikatów
            skipped += [c for c in unknown if c not in skipped]
            if cells:
                words.append(cells)
        # pusty akapit (lub złożony wyłącznie z nieznanych znaków) daje pustą linię
        lines += _wrap(words, width) or [[]]
    # usuwamy puste linie na samym końcu dokumentu
    while lines and not lines[-1]:
        lines.pop()
    return Braille(lines, skipped, width)