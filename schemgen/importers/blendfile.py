"""A reader for Blender's own `.blend` file format, without Blender.

A .blend file is a memory dump: a header, then blocks (`code`, size, the address the data had in
memory, the struct type, how many of them), ending with `ENDB`. The `DNA1` block (SDNA) describes
every struct the file uses — field names, types and sizes — so the file explains itself and a
reader works across Blender versions as long as it looks fields up by name. Pointers are the old
memory addresses; they lead to the block that started at that address.

This module only knows the format. `blend.py` uses it to pull meshes, materials and images out.
"""

from __future__ import annotations

import gzip
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
GZIP_MAGIC = b"\x1f\x8b"


_NOT_IDS = {b"DATA", b"DNA1", b"ENDB", b"REND", b"TEST", b"GLOB", b"USER"}


class BlendError(ValueError):
    """The file isn't a .blend this reader can open (the message says why, for a person)."""


@dataclass
class Field:
    name: str  # bare name: "co", "mat", "layers"
    type: str  # "float", "char", "MVert", …
    offset: int
    size: int  # bytes for the whole field (arrays included)
    pointer: bool  # `*name` (and `**name`)
    dims: tuple[int, ...]  # array dimensions, () for a scalar
    func: bool  # function pointer


@dataclass
class Struct:
    name: str
    size: int
    fields: dict[str, Field]


@dataclass
class Block:
    code: bytes
    sdna: int
    old: int  # address it had in memory
    count: int
    offset: int  # where its data starts in the file
    size: int
    owner: int = -1  # index of the datablock (ID) block this data belongs to


_SCALARS = {
    "char": "b",
    "uchar": "B",
    "short": "h",
    "ushort": "H",
    "int": "i",
    "uint": "I",
    "int8_t": "b",
    "uint8_t": "B",
    "int16_t": "h",
    "uint16_t": "H",
    "int32_t": "i",
    "uint32_t": "I",
    "int64_t": "q",
    "uint64_t": "Q",
    "long": "i",
    "ulong": "I",
    "float": "f",
    "double": "d",
    "bool": "?",
}


class BlendFile:
    """The blocks of a .blend file and the struct layouts its SDNA describes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        data = self.path.read_bytes()
        if data[:4] == ZSTD_MAGIC:
            data = _unzstd(data, self.path.name)
        elif data[:2] == GZIP_MAGIC:
            try:
                data = gzip.decompress(data)
            except (OSError, EOFError) as exc:
                raise BlendError(f"{self.path.name} is a damaged compressed .blend ({exc})") from exc
        self.data = data
        self._read_header()
        self.blocks: list[Block] = []
        self.by_address: dict[int, Block] = {}
        self.ids: dict[int, Block] = {}  # address → datablock (ID) block
        self._ranges: dict[int, tuple[int, int]] = {}  # owner → its blocks' index range
        self._scopes: dict[int, dict[int, Block]] = {}
        self._read_blocks()
        self.structs: list[Struct] = []
        self.struct_index: dict[str, int] = {}
        self._read_sdna()

    # -- file layout ----------------------------------------------------------------
    def _read_header(self) -> None:
        self.endian: Literal["<", ">"]
        d = self.data
        if not d.startswith(b"BLENDER"):
            raise BlendError(f"{self.path.name} is not a Blender file")
        new = re.match(rb"BLENDER(\d\d)-(\d\d)([vV])(\d{4})", d[:17])
        if new:  # Blender 5.0+: 17-byte header, 64-bit block sizes
            self.header_size = int(new[1])
            self.ptr_size = 8
            self.endian = "<" if new[3] == b"v" else ">"
            ver = int(new[4])
            self.large_bhead = int(new[2]) >= 1
        else:
            old = re.match(rb"BLENDER([_-])([vV])(\d{3})", d[:12])
            if not old:
                raise BlendError(f"{self.path.name} has a .blend header this reader doesn't know")
            self.header_size = 12
            self.ptr_size = 4 if old[1] == b"_" else 8
            self.endian = "<" if old[2] == b"v" else ">"
            ver = int(old[3])
            self.large_bhead = False
        self.version = (ver // 100, ver % 100)
        self.ptr_fmt = self.endian + ("I" if self.ptr_size == 4 else "Q")

    def _read_blocks(self) -> None:
        d, e = self.data, self.endian
        pos = self.header_size
        if self.large_bhead:
            head = struct.Struct(e + "4siQqq")  # code, sdna, old, len, nr
        elif self.ptr_size == 8:
            head = struct.Struct(e + "4siQii")  # code, len, old, sdna, nr
        else:
            head = struct.Struct(e + "4siIii")
        owner = -1
        while pos + head.size <= len(d):
            vals = head.unpack_from(d, pos)
            if self.large_bhead:
                code, sdna, old, size, count = vals
            else:
                code, size, old, sdna, count = vals
            pos += head.size
            if code == b"ENDB":
                break
            if size < 0 or pos + size > len(d):
                raise BlendError(f"{self.path.name} is cut short or damaged")
            index = len(self.blocks)
            if code in _NOT_IDS:
                if code != b"DATA":
                    owner = -1
            else:  # a datablock: it and the DATA blocks after it are one scope
                owner = index
            block = Block(code, sdna, old, count, pos, size, owner)
            if code not in _NOT_IDS and old:
                self.ids[old] = block
            self.blocks.append(block)
            if owner >= 0:
                start, _ = self._ranges.get(owner, (index, index))
                self._ranges[owner] = (start, index + 1)
            if old:
                self.by_address.setdefault(old, block)
            pos += size

    def _read_sdna(self) -> None:
        dna = next((b for b in self.blocks if b.code == b"DNA1"), None)
        if dna is None:
            raise BlendError(f"{self.path.name} has no structure description (DNA1 block)")
        d, e = self.data, self.endian
        pos = dna.offset

        def expect(tag: bytes) -> None:
            nonlocal pos
            pos = dna.offset + ((pos - dna.offset + 3) & ~3)  # aligned within the block
            if d[pos : pos + 4] != tag:
                raise BlendError(f"{self.path.name}: damaged structure description ({tag!r})")
            pos += 4

        def strings(n: int) -> list[str]:
            nonlocal pos
            out = []
            for _ in range(n):
                end = d.index(b"\0", pos)
                out.append(d[pos:end].decode("latin-1"))
                pos = end + 1
            return out

        expect(b"SDNA")
        expect(b"NAME")
        n_names = struct.unpack_from(e + "i", d, pos)[0]
        pos += 4
        names = strings(n_names)
        expect(b"TYPE")
        n_types = struct.unpack_from(e + "i", d, pos)[0]
        pos += 4
        types = strings(n_types)
        expect(b"TLEN")
        lens = struct.unpack_from(e + f"{n_types}h", d, pos)
        pos += 2 * n_types
        expect(b"STRC")
        n_structs = struct.unpack_from(e + "i", d, pos)[0]
        pos += 4
        self.type_size = {t: (lens[i] & 0xFFFF) for i, t in enumerate(types)}
        for _ in range(n_structs):
            ti, nf = struct.unpack_from(e + "hh", d, pos)
            pos += 4
            raw = struct.unpack_from(e + f"{2 * nf}h", d, pos)
            pos += 4 * nf
            fields: dict[str, Field] = {}
            off = 0
            for k in range(nf):
                ftype = types[raw[2 * k]]
                fname = names[raw[2 * k + 1]]
                f = self._field(ftype, fname, off)
                fields.setdefault(f.name, f)
                off += f.size
            sname = types[ti]
            self.struct_index[sname] = len(self.structs)
            self.structs.append(Struct(sname, self.type_size[sname], fields))

    def _field(self, ftype: str, fname: str, offset: int) -> Field:
        func = fname.startswith("(*")
        pointer = fname.startswith("*") or func
        dims = tuple(int(n) for n in re.findall(r"\[(\d+)\]", fname))
        bare = re.sub(r"[\*\(\)\[\]\d]+$", "", re.sub(r"^[\(\*]+", "", fname))
        bare = bare.split("[")[0].rstrip(")")
        unit = self.ptr_size if pointer else self.type_size.get(ftype, 0)
        n = 1
        for k in dims:
            n *= k
        return Field(bare, ftype, offset, unit * n, pointer, dims, func)

    # -- access ----------------------------------------------------------------------
    def dt(self, code: str) -> np.dtype[Any]:
        """A numpy dtype (`"i4"`, `"f4"`, `"Q"`, …) in the file's byte order."""
        out: np.dtype[Any] = np.dtype(code).newbyteorder(self.endian)
        return out

    def struct_of(self, block: Block) -> Struct:
        return self.structs[block.sdna]

    def find(self, code: bytes) -> Iterator[Block]:
        return (b for b in self.blocks if b.code == code)

    def deref(self, address: int, owner: int = -1) -> Block | None:
        """The block a pointer leads to. Blender resolves a datablock's pointers among that
        datablock's own blocks first (5.0 files reuse addresses across datablocks), then among
        datablocks."""
        if not address:
            return None
        if owner >= 0:
            scope = self._scopes.get(owner)
            if scope is None:
                start, end = self._ranges.get(owner, (0, 0))
                scope = {}
                for b in self.blocks[start:end]:
                    if b.old:
                        scope.setdefault(b.old, b)
                self._scopes[owner] = scope
            hit = scope.get(address)
            if hit is not None:
                return hit
        return self.ids.get(address) or self.by_address.get(address)

    def bytes_of(self, block: Block) -> bytes:
        return self.data[block.offset : block.offset + block.size]

    def item(self, block: Block, index: int = 0, as_struct: str | None = None) -> Item:
        """The `index`-th struct in a block (read as `as_struct` when given)."""
        s = self.structs[self.struct_index[as_struct]] if as_struct else self.struct_of(block)
        return Item(self, s, block.offset + index * s.size, block.owner)

    def at(self, address: int, as_struct: str | None = None, owner: int = -1) -> Item | None:
        """The struct a pointer points at."""
        block = self.deref(address, owner)
        return self.item(block, 0, as_struct) if block is not None else None

    def array(self, address: int, dtype: Any, count: int, owner: int = -1) -> np.ndarray[Any, Any] | None:
        """`count` values of `dtype` from the block at `address` (None if missing or short)."""
        block = self.deref(address, owner)
        if block is None:
            return None
        dt = self.dt(dtype)
        need = dt.itemsize * count
        if block.size < need:
            return None
        return np.frombuffer(self.data, dtype=dt, count=count, offset=block.offset).astype(
            np.dtype(dtype).newbyteorder("=")
        )

    def struct_array(
        self, address: int, struct_name: str, count: int, owner: int = -1
    ) -> np.ndarray[Any, Any] | None:
        """A block of `count` structs as a numpy structured array (only the plain fields)."""
        block = self.deref(address, owner)
        if block is None or struct_name not in self.struct_index:
            return None
        s = self.structs[self.struct_index[struct_name]]
        if block.size < s.size * count:
            count = block.size // s.size
        names, formats, offsets = [], [], []
        for f in s.fields.values():
            code = _SCALARS.get(f.type)
            if code is None or f.pointer:
                continue
            base = self.dt(code)
            names.append(f.name)
            formats.append((base, f.dims) if f.dims else base)
            offsets.append(f.offset)
        dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": s.size})
        return np.frombuffer(self.data, dtype=dt, count=count, offset=block.offset)

    def list_base(self, item: Item, field: str, as_struct: str | None = None) -> Iterator[Item]:
        """Walk a ListBase (`first`/`last` of a doubly linked list whose items start with `next`)."""
        lb = item.sub(field)
        address = lb.ptr("first")
        seen: set[int] = set()
        while address and address not in seen:
            seen.add(address)
            node = self.at(address, as_struct, item.owner)
            if node is None:
                break
            yield node
            address = node.ptr("next")


class Item:
    """One struct inside the file, read field by field on demand."""

    __slots__ = ("file", "struct", "offset", "owner")

    def __init__(self, file: BlendFile, struct_: Struct, offset: int, owner: int = -1) -> None:
        self.file = file
        self.struct = struct_
        self.offset = offset
        self.owner = owner  # the datablock whose pointers this struct's pointers are

    def has(self, name: str) -> bool:
        return name in self.struct.fields

    def _f(self, name: str) -> Field:
        try:
            return self.struct.fields[name]
        except KeyError:
            raise KeyError(f"{self.struct.name} has no field {name!r}") from None

    def get(self, name: str, default: Any = None) -> Any:
        """A scalar, an array (as a list / nested list), or a string for `char[...]`."""
        if name not in self.struct.fields:
            return default
        f = self.struct.fields[name]
        fl = self.file
        pos = self.offset + f.offset
        if f.pointer:
            if f.dims:
                n = f.size // fl.ptr_size
                return list(
                    struct.unpack_from(fl.endian + ("I" if fl.ptr_size == 4 else "Q") * n, fl.data, pos)
                )
            return struct.unpack_from(fl.ptr_fmt, fl.data, pos)[0]
        if f.type == "char" and f.dims:
            raw = fl.data[pos : pos + f.size]
            return raw.split(b"\0", 1)[0].decode("utf-8", "replace")
        code = _SCALARS.get(f.type)
        if code is None:
            return default
        if not f.dims:
            return struct.unpack_from(fl.endian + code, fl.data, pos)[0]
        n = f.size // struct.calcsize(code)
        flat = np.frombuffer(fl.data, dtype=fl.dt(code), count=n, offset=pos)
        return flat.reshape(f.dims).astype(np.dtype(code).newbyteorder("=")).tolist()

    def first(self, *names: str, default: Any = None) -> Any:
        """The first of several field names this file has (fields get renamed between versions)."""
        for n in names:
            if n in self.struct.fields:
                return self.get(n)
        return default

    def ptr(self, name: str) -> int:
        f = self.struct.fields.get(name)
        if f is None or not f.pointer:
            return 0
        return int(struct.unpack_from(self.file.ptr_fmt, self.file.data, self.offset + f.offset)[0])

    def sub(self, name: str) -> Item:
        """An embedded struct field (e.g. `id`, `vdata`)."""
        f = self._f(name)
        return Item(
            self.file, self.file.structs[self.file.struct_index[f.type]], self.offset + f.offset, self.owner
        )

    def deref(self, name: str, as_struct: str | None = None) -> Item | None:
        return self.file.at(self.ptr(name), as_struct, self.owner)

    @property
    def id_name(self) -> str:
        """The datablock name without its two-letter code ("OBCube" → "Cube")."""
        return str(self.sub("id").get("name", ""))[2:]


def _unzstd(data: bytes, name: str) -> bytes:
    try:
        import zstandard
    except ImportError:
        try:
            from compression import zstd  # Python 3.14+
        except ImportError:
            raise BlendError(
                f"{name} was saved with Blender's 'Compress' option, which this reader can't unpack: "
                "open it in Blender, untick File > Save As > Compress, save, and drop it again — "
                "or export it as .glb"
            ) from None
        return bytes(zstd.decompress(data))
    return bytes(zstandard.ZstdDecompressor().decompressobj().decompress(data))
