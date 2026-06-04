"""Minimal GGUF header and tensor parser.

The parser extracts metadata and tensor descriptors from GGUF files. It does
not decode tensor payloads; mmap_loader exposes tensor bytes as memoryviews.
"""

import struct


GGUF_MAGIC = b"GGUF"

GGUF_ALIGNMENT = 32


VALUE_TYPES = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}

TYPE_SIZES = {
    0: 4,      # F32
    1: 2,      # F16
    2: 18,     # Q4_0 block, 32 values
    3: 20,     # Q4_1 block, 32 values
    6: 22,     # Q5_0 block, 32 values
    7: 24,     # Q5_1 block, 32 values
    8: 34,     # Q8_0 block, 32 values
    9: 40,     # Q8_1 block, 32 values
    10: 84,    # Q2_K block, 256 values
    11: 110,   # Q3_K block, 256 values
    12: 144,   # Q4_K block, 256 values
    13: 176,   # Q5_K block, 256 values
    14: 210,   # Q6_K block, 256 values
    15: 292,   # Q8_K block, 256 values
    20: 18,    # IQ4_NL block, 32 values
    24: 1,     # I8
    25: 2,     # I16
    26: 4,     # I32
    27: 8,     # I64
    28: 8,     # F64
    30: 2,     # BF16
}

BLOCK_SIZES = {
    0: 1,
    1: 1,
    2: 32,
    3: 32,
    6: 32,
    7: 32,
    8: 32,
    9: 32,
    10: 256,
    11: 256,
    12: 256,
    13: 256,
    14: 256,
    15: 256,
    20: 32,
    24: 1,
    25: 1,
    26: 1,
    27: 1,
    28: 1,
    29: 256,
    30: 1,
}


class GGUFParser:
    """Parse GGUF metadata and tensor index from bytes or mmap."""

    def __init__(self, data):
        self.data = data
        self.offset = 0

    def parse(self):
        self.offset = 0
        magic = self._read(4)
        if magic != GGUF_MAGIC:
            raise ValueError("not a GGUF file")

        version = self._u32()
        if version < 2:
            raise ValueError("GGUF version %d is not supported" % version)

        tensor_count = self._u64()
        metadata_count = self._u64()
        metadata = {}

        for _ in range(metadata_count):
            key = self._string()
            value_type = self._u32()
            metadata[key] = self._value(value_type)

        tensor_infos = []
        for _ in range(tensor_count):
            name = self._string()
            ndim = self._u32()
            dims = [self._u64() for _ in range(ndim)]
            tensor_type = self._u32()
            relative_offset = self._u64()
            tensor_infos.append({
                "name": name,
                "dims": dims,
                "type": tensor_type,
                "relative_offset": relative_offset,
            })

        data_start = self._align(self.offset, int(metadata.get("general.alignment", GGUF_ALIGNMENT)))
        tensors = {}
        sorted_infos = sorted(tensor_infos, key=lambda item: item["relative_offset"])
        for index, info in enumerate(sorted_infos):
            element_count = 1
            for dim in info["dims"]:
                element_count *= dim
            payload_nbytes = self._tensor_nbytes(element_count, info["type"])
            data_offset = data_start + info["relative_offset"]
            if index + 1 < len(sorted_infos):
                available = sorted_infos[index + 1]["relative_offset"] - info["relative_offset"]
            else:
                available = max(0, len(self.data) - data_offset)
            nbytes = min(payload_nbytes, available) if payload_nbytes is not None else available
            info["data_offset"] = data_start + info["relative_offset"]
            info["nbytes"] = nbytes
            tensors[info["name"]] = info

        return {
            "version": version,
            "tensor_count": tensor_count,
            "metadata_count": metadata_count,
            "metadata": metadata,
            "data_start": data_start,
            "tensors": tensors,
        }

    def _read(self, size):
        chunk = self.data[self.offset:self.offset + size]
        if len(chunk) != size:
            raise EOFError("unexpected end of GGUF file")
        self.offset += size
        return bytes(chunk)

    def _u32(self):
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self._read(8))[0]

    def _string(self):
        length = self._u64()
        return self._read(length).decode("utf-8")

    def _value(self, value_type):
        if value_type == 0:
            return struct.unpack("<B", self._read(1))[0]
        if value_type == 1:
            return struct.unpack("<b", self._read(1))[0]
        if value_type == 2:
            return struct.unpack("<H", self._read(2))[0]
        if value_type == 3:
            return struct.unpack("<h", self._read(2))[0]
        if value_type == 4:
            return self._u32()
        if value_type == 5:
            return struct.unpack("<i", self._read(4))[0]
        if value_type == 6:
            return struct.unpack("<f", self._read(4))[0]
        if value_type == 7:
            return bool(struct.unpack("<?", self._read(1))[0])
        if value_type == 8:
            return self._string()
        if value_type == 9:
            item_type = self._u32()
            count = self._u64()
            return [self._value(item_type) for _ in range(count)]
        if value_type == 10:
            return self._u64()
        if value_type == 11:
            return struct.unpack("<q", self._read(8))[0]
        if value_type == 12:
            return struct.unpack("<d", self._read(8))[0]
        raise ValueError("unsupported GGUF metadata value type %d" % value_type)

    def _align(self, offset, alignment):
        if alignment <= 0:
            return offset
        return ((offset + alignment - 1) // alignment) * alignment

    def _tensor_nbytes(self, element_count, tensor_type):
        if tensor_type not in TYPE_SIZES or tensor_type not in BLOCK_SIZES:
            return None
        block = BLOCK_SIZES[tensor_type]
        type_size = TYPE_SIZES[tensor_type]
        blocks = (element_count + block - 1) // block
        return blocks * type_size
