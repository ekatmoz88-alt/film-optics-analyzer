from __future__ import annotations

import struct
from pathlib import Path
import pytest
from film_optics.importers.material_dat import (
    MaterialFormatError,
    load_material_dat,
    parse_material_dat,
)


def _pack_extended(value: float) -> bytes:
    if value == 0.0:
        return b"\x05" + b"\x00" * 10
    sign = 0x8000 if value < 0 else 0
    v = abs(value)
    exp = 16383
    while v >= 2.0:
        v /= 2.0
        exp += 1
    while v < 1.0:
        v *= 2.0
        exp -= 1
    mant = int(round(v * (1 << 63)))
    return b"\x05" + struct.pack("<QH", mant, sign | exp)


def _pack_string(text: str) -> bytes:
    raw = text.encode("cp1251")
    return b"\x06" + bytes([len(raw)]) + raw


def test_parse_synthetic_delphi_material_stream():
    payload = bytearray()
    payload += b"\x02\x02"  # MaterialsCount = 2
    # Record 1: Воздух (без таблицы дисперсии)
    payload += _pack_string("Воздух")
    payload += _pack_extended(1.0)
    payload += _pack_extended(0.0)
    payload += b"\x01" + _pack_string("комментарий") + b"\x00"
    payload += b"\x02\x00"  # TableLen = 0
    # Record 2: ZnSe (2 точки дисперсии)
    payload += _pack_string("ZnSe")
    payload += _pack_extended(2.4)
    payload += _pack_extended(0.002)
    payload += b"\x01\x00"  # пустой список комментариев
    payload += b"\x02\x02"  # TableLen = 2
    payload += _pack_extended(0.5) + _pack_extended(2.55) + _pack_extended(0.005)
    payload += _pack_extended(1.0) + _pack_extended(2.48) + _pack_extended(0.0)

    records = parse_material_dat(bytes(payload))
    assert len(records) == 2
    assert records[0].name == "Воздух"
    assert records[0].const_n == pytest.approx(1.0)
    assert records[0].comments == ("комментарий",)
    assert records[0].table == ()
    assert records[1].name == "ZnSe"
    assert len(records[1].table) == 2
    assert records[1].table[0] == pytest.approx((0.5, 2.55, 0.005))


def test_parse_rejects_trailing_bytes():
    payload = b"\x02\x00\xFF"
    with pytest.raises(MaterialFormatError):
        parse_material_dat(payload)


def test_parse_real_material_dat_files():
    candidates = [
        Path("/media/kate/B2F7-91F7/Material.dat"),
        Path("/media/kate/B2F7-91F7/FilmMgr/Material.dat"),
        Path("/home/kate/Документы/Катя/Мои бумаги/домашние материалы/Material.dat"),
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        pytest.skip("Real Material.dat files not present")
    for p in existing:
        mats = load_material_dat(p)
        assert len(mats) >= 1
        assert all(isinstance(m.name, str) and len(m.name) > 0 for m in mats)
