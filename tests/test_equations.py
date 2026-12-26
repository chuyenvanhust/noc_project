"""Mọi công thức của báo cáo phải chuyển được sang OMML."""
from pathlib import Path
import sys

from lxml import etree
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from equations import EQ
from latex_omml import display, inline


@pytest.mark.parametrize("name", EQ)
def test_equation_converts_to_word_math(name):
    xml = etree.tostring(display(EQ[name], "1.1"), encoding="unicode")
    assert "\\" not in xml and "$" not in xml


def test_structures_and_decimal_comma():
    xml = etree.tostring(inline(r"\frac{a}{b} + x_i^{2} < 0{,}15"), encoding="unicode")
    assert "<m:f>" in xml and "<m:sSubSup>" in xml and "0,15" in xml


def test_unknown_command_is_rejected():
    with pytest.raises(ValueError):
        inline(r"\unknowncommand x")
