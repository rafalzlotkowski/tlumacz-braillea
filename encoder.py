"""Tekst polski -> Braille: kodowanie, łamanie na linie i strony, eksport do PEF."""
import uuid
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from letters import BRAILLE_DICT, BRAILLE_DIGITS, CAPITAL_SIGN, NUMBER_SIGN

CHAR_TO_CELL = {ch: pat for pat, ch in BRAILLE_DICT.items()}
DIGIT_TO_CELL = {d: CHAR_TO_CELL[letter] for letter, d in BRAILLE_DIGITS.items()}
BLANK = CHAR_TO_CELL[" "]
HYPHEN = CHAR_TO_CELL["-"]

# Typograficzne warianty znaków sprowadzamy do tych z tabeli.
_NORMALIZE = str.maketrans({
    "–": "-", "—": "-", "‐": "-", "‑": "-", "“": "„", "«": "„", "»": "”",
    "…": "...", "\u00a0": " ", "\t": " ",
})

def _code(c):
    return sum(v << i for i, v in enumerate(c))


def _normalize(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out, prev = [], " "
    for ch in text:
        if ch == '"':  # prosty cudzysłów: otwierający na początku słowa, zamykający w pozostałych miejscach
            ch = "„" if prev in " \n([" else "”"
        out.append(ch)
        prev = ch
    return "".join(out).translate(_NORMALIZE)


def encode_word(word):
    """Koduje jedno słowo (bez spacji). Zwraca (komórki, pominięte znaki)."""
    letters = [c for c in word if c.isalpha()]
    all_caps = len(letters) >= 2 and all(c.isupper() for c in letters)
    cells, unknown = [], []
    number = caps_done = False
    for ch in word:
        if ch in DIGIT_TO_CELL:
            if not number:
                cells.append(NUMBER_SIGN)
                number = True
            cells.append(DIGIT_TO_CELL[ch])
            continue
        low = ch.lower()
        if low not in CHAR_TO_CELL or low == " ":
            unknown.append(ch)
            continue
        if ch not in ",.":
            number = False
        if ch.isupper():
            if not all_caps:
                cells.append(CAPITAL_SIGN)
            elif not caps_done:  # całe słowo wielkimi literami: podwójny znak na początku
                cells += [CAPITAL_SIGN, CAPITAL_SIGN]
                caps_done = True
        cells.append(CHAR_TO_CELL[low])
    return cells, unknown


def _wrap(words, width):
    """Układa słowa w linie o szerokości do width komórek; za długie słowa dzieli łącznikiem."""
    lines, cur = [], []
    for w in words:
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
    return [lines[i:i + rows] for i in range(0, len(lines), rows)] or [[]]


@dataclass
class Braille:
    lines: list = field(default_factory=list)    # linia = lista komórek; pusta lista = pusty wiersz
    skipped: list = field(default_factory=list)  # znaki spoza tabeli, które pominięto
    width: int = 32

    @staticmethod
    def _row(line):
        return "".join(chr(0x2800 + _code(c)) for c in line)

    def unicode(self):
        """Tekst ze znakami ⠁⠃⠉ do pokazania na ekranie."""
        return "\n".join(self._row(line) for line in self.lines)

    def pef(self, rows=25, title="Braille"):
        """Plik PEF (XML) do programów obsługujących drukarki brajlowskie."""
        pages = "".join(
            "<page>" + "".join(f"<row>{self._row(line)}</row>" for line in page) + "</page>"
            for page in _pages(self.lines, rows))
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<pef xmlns="http://www.daisy.org/ns/2008/pef" version="2008-1"><head>'
            '<meta xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:format>application/x-pef+xml</dc:format>'
            f'<dc:identifier>urn:uuid:{uuid.uuid4()}</dc:identifier>'
            f'<dc:title>{escape(title)}</dc:title><dc:language>pl</dc:language></meta></head>'
            f'<body><volume cols="{self.width}" rows="{rows}" rowgap="0" duplex="false">'
            f'<section>{pages}</section></volume></body></pef>')


def encode_text(text, width=32):
    """Tekst -> Braille podzielony na linie o szerokości width (domyślnie 32 komórki)."""
    if width < 2:
        raise ValueError("Szerokość linii musi wynosić co najmniej 2 komórki.")
    lines, skipped = [], []
    for para in _normalize(text).split("\n"):
        words = []
        for w in para.split():
            cells, unknown = encode_word(w)
            skipped += [c for c in unknown if c not in skipped]
            if cells:
                words.append(cells)
        lines += _wrap(words, width) or [[]]
    while lines and not lines[-1]:
        lines.pop()
    return Braille(lines, skipped, width)