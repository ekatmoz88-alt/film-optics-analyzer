from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path


class MaterialFormatError(ValueError):
    """Raised when Material.dat has an invalid binary structure."""


@dataclass(frozen=True)
class MaterialDataEntry:
    """Additional optical data entry, including RefractiveIndex.INFO data."""

    kind: str
    formula: int | None = None
    wavelength_range: tuple[float, float] | None = None
    coefficients: tuple[float, ...] = ()
    table: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class MaterialRecord:
    name: str
    const_n: float
    const_k: float
    comments: tuple[str, ...]
    table: tuple[tuple[float, float, float], ...]
    data_entries: tuple[MaterialDataEntry, ...] = ()
    references: str = ""
    notes: str = ""
    author: str = ""
    source_path: str = ""
    specs: tuple[tuple[str, str], ...] = ()
    source: dict | None = None
    sources: tuple[dict, ...] = ()


class DelphiReader:
    """Binary stream reader matching Delphi TReader methods in FilmMgr.exe."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read_exact(self, size: int) -> bytes:
        end = self.pos + size
        if end > len(self.data):
            raise MaterialFormatError(
                f"Unexpected end of Material.dat at offset 0x{self.pos:X}"
            )
        result = self.data[self.pos:end]
        self.pos = end
        return result

    def read_byte(self) -> int:
        return self.read_exact(1)[0]

    def read_extended(self) -> float:
        raw = self.read_exact(10)
        mantissa, sign_exp = struct.unpack("<QH", raw)
        exponent = sign_exp & 0x7FFF
        negative = bool(sign_exp & 0x8000)

        if exponent == 0 and mantissa == 0:
            return 0.0

        value = mantissa * (2.0 ** (exponent - 16383 - 63))
        return -value if negative else value

    def read_integer(self) -> int:
        """Matches TReader.ReadInteger (FUN_00415a4c): tags 0x02, 0x03, 0x04."""
        offset = self.pos
        tag = self.read_byte()
        if tag == 0x02:  # vaInt8 (unsigned byte in Delphi TWriter for 0..127)
            return self.read_byte()
        if tag == 0x03:  # vaInt16
            return struct.unpack("<h", self.read_exact(2))[0]
        if tag == 0x04:  # vaInt32
            return struct.unpack("<i", self.read_exact(4))[0]
        raise MaterialFormatError(
            f"Expected integer tag (0x02..0x04), got 0x{tag:02X} at offset 0x{offset:X}"
        )

    def read_float(self) -> float:
        """Matches TReader.ReadFloat (FUN_00415840): 0x05 -> 10-byte Extended, else ReadInteger."""
        tag = self.read_byte()
        if tag == 0x05:  # vaExtended
            return self.read_extended()
        self.pos -= 1
        return float(self.read_integer())

    def read_string(self) -> str:
        """Matches TReader.ReadString (FUN_00416784): tag 0x06 + 1-byte length + cp1251."""
        offset = self.pos
        tag = self.read_byte()
        if tag != 0x06:  # vaString
            raise MaterialFormatError(
                f"Expected string tag 0x06, got 0x{tag:02X} at offset 0x{offset:X}"
            )
        length = self.read_byte()
        return self.read_exact(length).decode("cp1251")

    def read_list(self) -> list[str]:
        """Matches Delphi TStrings list: vaList (0x01) -> strings (0x06) -> vaNull (0x00)."""
        offset = self.pos
        tag = self.read_byte()
        if tag != 0x01:  # vaList
            raise MaterialFormatError(
                f"Expected vaList tag 0x01, got 0x{tag:02X} at offset 0x{offset:X}"
            )
        items: list[str] = []
        while True:
            if self.pos >= len(self.data):
                raise MaterialFormatError("Unexpected end of Material.dat inside list")
            if self.data[self.pos] == 0x00:  # vaNull
                self.read_byte()
                return items
            items.append(self.read_string())


def parse_material_dat(data: bytes) -> list[MaterialRecord]:
    reader = DelphiReader(data)
    materials_count = reader.read_integer()
    if materials_count < 0:
        raise MaterialFormatError(f"Invalid MaterialsCount={materials_count}")

    materials: list[MaterialRecord] = []
    for _ in range(materials_count):
        name = reader.read_string()
        const_n = reader.read_float()
        const_k = reader.read_float()
        comments = reader.read_list()
        table_length = reader.read_integer()
        if table_length < 0:
            raise MaterialFormatError(f"{name}: invalid TableLen={table_length}")

        table: list[tuple[float, float, float]] = []
        for _ in range(table_length):
            x = reader.read_float()
            y = reader.read_float()
            z = reader.read_float()
            table.append((x, y, z))

        materials.append(
            MaterialRecord(
                name=name,
                const_n=const_n,
                const_k=const_k,
                comments=tuple(comments),
                table=tuple(table),
            )
        )

    if reader.pos != len(data):
        raise MaterialFormatError(
            f"Unexpected trailing bytes in Material.dat: consumed {reader.pos} of {len(data)}"
        )

    return materials


def load_material_dat(path: str | Path) -> list[MaterialRecord]:
    return parse_material_dat(Path(path).read_bytes())
