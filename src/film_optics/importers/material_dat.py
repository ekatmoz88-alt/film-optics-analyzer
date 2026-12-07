
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path


class MaterialFormatError(ValueError):
    """Raised when Material.dat has an invalid binary structure."""


@dataclass(frozen=True)
class MaterialRecord:
    name: str
    const_n: float
    const_k: float
    comments: tuple[str, ...]
    table: tuple[tuple[float, float, float], ...]


class DelphiReader:
    """Reader for the Delphi TWriter value tags used by Material.dat."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def read_exact(self, size: int) -> bytes:
        end = self.pos + size
        if end > len(self.data):
            raise MaterialFormatError("Unexpected end of Material.dat")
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

        value = mantissa * 2.0 ** (exponent - 16383 - 63)
        return -value if negative else value

    def read_value(self):
        tag = self.read_byte()

        if tag == 0:  # vaNull
            return None
        if tag == 1:  # vaList
            values = []
            while True:
                value = self.read_value()
                if value is None:
                    return values
                values.append(value)
        if tag == 2:  # vaInt8
            return self.read_byte()
        if tag == 3:  # vaInt16
            return struct.unpack("<h", self.read_exact(2))[0]
        if tag == 4:  # vaInt32
            return struct.unpack("<i", self.read_exact(4))[0]
        if tag == 5:  # vaExtended
            return self.read_extended()
        if tag == 6:  # vaString
            length = self.read_byte()
            return self.read_exact(length).decode("cp1251")

        raise MaterialFormatError(
            f"Unsupported Delphi value tag {tag} at offset {self.pos - 1}"
        )


def parse_material_dat(data: bytes) -> list[MaterialRecord]:
    reader = DelphiReader(data)

    if reader.read_byte() != 1:
        raise MaterialFormatError("Expected Delphi vaList at file start")

    materials = []

    while reader.pos < len(data) and data[reader.pos] != 0:
        name = reader.read_value()
        const_n = reader.read_value()
        const_k = reader.read_value()
        comments = reader.read_value()

        if not isinstance(name, str):
            raise MaterialFormatError("Material name must be a string")
        if not isinstance(const_n, (int, float)):
            raise MaterialFormatError(f"{name}: invalid ConstN")
        if not isinstance(const_k, (int, float)):
            raise MaterialFormatError(f"{name}: invalid ConstK")
        if not isinstance(comments, list):
            raise MaterialFormatError(f"{name}: comments must be a list")

        # TableLen is a raw byte, not a Delphi tagged value.
        table_length = reader.read_byte()
        table = []

        for _ in range(table_length):
            row = tuple(reader.read_value() for _ in range(3))
            if not all(isinstance(v, (int, float)) for v in row):
                raise MaterialFormatError(f"{name}: invalid table row")
            table.append(tuple(float(v) for v in row))

        materials.append(
            MaterialRecord(
                name=name,
                const_n=float(const_n),
                const_k=float(const_k),
                comments=tuple(str(item) for item in comments),
                table=tuple(table),
            )
        )

    if reader.pos < len(data):
        reader.read_byte()  # closing vaNull

    if reader.pos != len(data):
        raise MaterialFormatError("Unexpected trailing bytes in Material.dat")

    return materials


def load_material_dat(path: str | Path) -> list[MaterialRecord]:
    return parse_material_dat(Path(path).read_bytes())
