import xml.etree.ElementTree as ET
import pytest

from encoder import encode_text, encode_word
from letters import CAPITAL_SIGN, NUMBER_SIGN, TERMINATOR, cell, decode_cells


def test_polish_diacritics_and_skipped_chars():
    b = encode_text("żółć ąęśźń ~§")
    assert b.skipped == ["~", "§"]
    assert b.unicode()


def test_decode_cells_numbers_comma_and_terminator():
    # #12,34|a -> "12,34a" (kasownik kończy tryb liczby, więc 'a' zostaje literą)
    patterns = [
        NUMBER_SIGN,
        cell("1"),      # a -> 1
        cell("12"),     # b -> 2
        cell("2"),      # , wewnątrz liczby
        cell("14"),     # c -> 3
        cell("145"),    # d -> 4
        TERMINATOR,
        cell("1"),      # a -> "a"
    ]
    assert decode_cells(patterns) == ["", "1", "2", ",", "3", "4", "", "a"]


def test_decode_cells_single_vs_all_caps_reset_on_space():
    patterns = [
        CAPITAL_SIGN, CAPITAL_SIGN,
        cell("14"),     # c -> C
        cell("135"),    # o -> O
        cell(""),       # spacja resetuje tryb wielkich liter
        cell("1"),      # a -> a
    ]
    assert decode_cells(patterns) == ["", "", "C", "O", " ", "a"]


def test_pef_xml_is_valid_and_escapes_title():
    b = encode_text("test", width=20)
    xml_str = b.pef(rows=10, title='Test & "Braille"')
    root = ET.fromstring(xml_str)
    assert root.tag.endswith("pef")
    titles = [el.text for el in root.iter() if el.tag.endswith("title")]
    assert titles == ['Test & "Braille"']


def test_invalid_width_raises():
    with pytest.raises(ValueError):
        encode_text("abc", width=1)