"""Tablice znaków polskiego Braille'a (6-punkt) oraz dekoder oparty o automat stanów."""

# znak zastępczy dla wzorca kropek nieobecnego w słowniku
UNKNOWN_CHAR = "*"


def cell(dots: str) -> tuple:
    """Buduje 6-elementową krotkę (0/1) dla podanych numerów kropek 1..6.

    Przykład: `cell('145') -> (1, 0, 0, 1, 1, 0)`.
    """
    return tuple(1 if str(i) in dots else 0 for i in range(1, 7))


# polskie litery (w tym znaki diakrytyczne) oraz litery spoza polskiego alfabetu (q, v, x)
_LETTERS = {
    "a": "1", "b": "12", "c": "14", "d": "145", "e": "15", "f": "124",
    "g": "1245", "h": "125", "i": "24", "j": "245", "k": "13", "l": "123",
    "m": "134", "n": "1345", "o": "135", "p": "1234", "q": "12345",
    "r": "1235", "s": "234", "t": "2345", "u": "136", "v": "1236",
    "w": "2456", "x": "1346", "y": "13456", "z": "1356",
    "ą": "16", "ć": "146", "ę": "156", "ł": "126", "ń": "1456",
    "ó": "346", "ś": "246", "ź": "2346", "ż": "12346",
}

# znaki interpunkcyjne, wybrane symbole i spacja (pusty wzorzec)
_PUNCT = {
    ",": "2", ";": "23", ":": "25", ".": "3", "?": "26", "!": "235",
    "-": "36", "„": "236", "”": "356", "(": "2356", "[": "12356", "]": "23456",
    "@": "345", "*": "35", "/": "256", "\\": "1246", " ": "",
}


# odwrotne mapowanie (wzór -> znak) używane przy odczycie komórek ze zdjęcia
BRAILLE_DICT = {cell(v): ch for ch, v in {**_LETTERS, **_PUNCT}.items()}
# asercja gwarantuje unikalność każdego wzorca w słowniku dekodującym
assert len(BRAILLE_DICT) == len(_LETTERS) + len(_PUNCT), "Powtórzony wzorzec w tabeli!"

# znaki sterujące: pojedyncze CAPITAL_SIGN to wielka litera, podwójne -> całe słowo wielkimi
CAPITAL_SIGN = cell("46")
NUMBER_SIGN = cell("3456")
SIGN_LABELS = {CAPITAL_SIGN: "^", NUMBER_SIGN: "#"}

# w Braille'u cyfry 1-0 zapisuje się jako litery a-j poprzedzone znakiem liczby
BRAILLE_DIGITS = dict(zip("abcdefghij", "1234567890"))

TERMINATOR = cell("6")
assert TERMINATOR not in BRAILLE_DICT, "Kasownik koliduje z wzorcem w tabeli!"
SIGN_LABELS = {CAPITAL_SIGN: "^", NUMBER_SIGN: "#", TERMINATOR: "|"}

def decode_cells(patterns):
    """Dekoduje sekwencję wzorców komórek za pomocą prostego automatu stanów.
    Zwraca listę fragmentów tekstu o długości równej `patterns` (pusty ciąg `""`
    dla znaków sterujących, aby zachować indeksowanie 1:1 względem komórek).
    """
    out = []
    upper_next = upper_word = number = False
    for pat in patterns:
        if pat == CAPITAL_SIGN:
            # znak wielkiej litery przerywa tryb liczby (po "1" + wielka litera nie trzeba kasownika)
            number = False
            # drugi kolejny znak wielkości przełącza tryb całego słowa wielkimi literami
            if upper_next:
                upper_word = True
            upper_next = True
            out.append("")
            continue
        if pat == NUMBER_SIGN:
            number = True
            out.append("")
            continue
        if pat == TERMINATOR and number:
            # kasownik ma sens tylko w trybie liczby; poza nim wzorzec traktujemy jak nieznany
            number = False
            out.append("")
            continue
        ch = BRAILLE_DICT.get(pat, UNKNOWN_CHAR)
        if ch == " ":
            # spacja kończy tryb liczby oraz wielkich liter (zarówno pojedynczego, jak i całego słowa)
            number = upper_next = upper_word = False
            out.append(" ")
            continue
        if number:
            if ch in BRAILLE_DIGITS:
                ch = BRAILLE_DIGITS[ch]
            elif ch not in ",.":
                # przecinek i kropka mogą występować wewnątrz liczby; inne znaki kończą tryb liczby
                number = False
        if upper_next or upper_word:
            ch = ch.upper()
            upper_next = False
        out.append(ch)
    return out