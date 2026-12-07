import math
import struct

import pytest

from film_optics.importers.material_dat import (
    MaterialFormatError,
    parse_material_dat,
)


def encode_extended(value: float) -> bytes:
    """Encode a Python float as Delphi 80-bit Extended."""
    if value == 0:
        return struct.pack("<QH", 0, 0)

    negative = value < 0
    mantissa, exponent = math.frexp(abs(value))
    integer_mantissa = round(mantissa * (2**64))
    sign_exponent = exponent + 16382

    if negative:
        sign_exponent |= 0x8000

    return struct.pack("<QH", integer_mantissa, sign_exponent)


def encode_string(value: str) -> bytes:
    raw = value.encode("cp1251")
    return b"\x06" + bytes([len(raw)]) + raw


def encode_number(value: float) -> bytes:
    return b"\x05" + encode_extended(value)


def make_material_file() -> bytes:
    return (
        b"\x01"
        + encode_string("Тестовый материал")
        + encode_number(1.5)
        + encode_number(0.02)
        + b"\x01" + encode_string("Тест") + b"\x00"
        + b"\x01"
        + encode_number(0.5)
        + encode_number(1.7)
        + encode_number(0.01)
        + b"\x00"
    )


def test_parse_material_record():
    materials = parse_material_dat(make_material_file())

    assert len(materials) == 1

    material = materials[0]
    assert material.name == "Тестовый материал"
    assert material.const_n == pytest.approx(1.5)
    assert material.const_k == pytest.approx(0.02)
    assert material.comments == ("Тест",)
    assert len(material.table) == 1
    assert material.table[0] == pytest.approx((0.5, 1.7, 0.01))


def test_reject_invalid_file_header():
    with pytest.raises(MaterialFormatError):
        parse_material_dat(b"\x00")


def test_reject_truncated_file():
    with pytest.raises(MaterialFormatError):
        parse_material_dat(b"\x01\x06\x05")
