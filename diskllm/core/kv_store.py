"""Memory-mapped Q8 KV cache stored on SSD."""

import mmap
import os
import struct


class MMapKVStore:
    """KV cache backed by a memory-mapped file.

    The cache stores keys and values as signed int8 values with one float32 scale
    for every key vector and every value vector. This keeps SSD footprint small
    while preserving enough metadata to dequantize active attention windows.

    Layout per layer:
        key bytes:   ctx_size * kv_heads * head_dim
        value bytes: ctx_size * kv_heads * head_dim
        key scales:  ctx_size * kv_heads * float32
        val scales:  ctx_size * kv_heads * float32
    """

    def __init__(self, path, num_layers, ctx_size, kv_heads, head_dim, create=True):
        if num_layers <= 0 or ctx_size <= 0 or kv_heads <= 0 or head_dim <= 0:
            raise ValueError("num_layers, ctx_size, kv_heads, and head_dim must be positive")

        self.path = os.path.abspath(path)
        self.num_layers = int(num_layers)
        self.ctx_size = int(ctx_size)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.vector_size = self.kv_heads * self.head_dim
        self.vector_count = self.ctx_size * self.kv_heads
        self.kv_bytes = self.ctx_size * self.vector_size
        self.scale_bytes = self.vector_count * 4
        self.layer_bytes = (self.kv_bytes * 2) + (self.scale_bytes * 2)
        self.total_bytes = self.layer_bytes * self.num_layers

        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        mode = "r+b" if os.path.exists(self.path) else "w+b"
        if not create and mode == "w+b":
            raise FileNotFoundError(self.path)

        self._file = open(self.path, mode)
        if create:
            self._file.truncate(self.total_bytes)
        elif os.path.getsize(self.path) < self.total_bytes:
            raise ValueError("KV cache file is smaller than the requested layout")

        self._mmap = mmap.mmap(self._file.fileno(), self.total_bytes)

    def close(self):
        self._mmap.flush()
        self._mmap.close()
        self._file.close()

    def flush(self):
        self._mmap.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def layer_offset(self, layer):
        self._check_layer(layer)
        return layer * self.layer_bytes

    def _key_offset(self, layer, token):
        self._check_token(token)
        return self.layer_offset(layer) + (token * self.vector_size)

    def _value_offset(self, layer, token):
        self._check_token(token)
        return self.layer_offset(layer) + self.kv_bytes + (token * self.vector_size)

    def _key_scale_offset(self, layer, token):
        self._check_token(token)
        return self.layer_offset(layer) + (self.kv_bytes * 2) + (token * self.kv_heads * 4)

    def _value_scale_offset(self, layer, token):
        self._check_token(token)
        return self.layer_offset(layer) + (self.kv_bytes * 2) + self.scale_bytes + (token * self.kv_heads * 4)

    def write_token(self, layer, token, keys, values):
        """Quantize and write one token's key/value vectors.

        keys and values are expected as nested sequences shaped
        [kv_heads][head_dim]. Values are quantized symmetrically to Q8.
        """

        self._check_layer(layer)
        self._check_token(token)
        if len(keys) != self.kv_heads or len(values) != self.kv_heads:
            raise ValueError("keys and values must contain kv_heads vectors")

        key_bytes, key_scales = self._quantize_vectors(keys)
        value_bytes, value_scales = self._quantize_vectors(values)

        self._mmap[self._key_offset(layer, token):self._key_offset(layer, token) + self.vector_size] = key_bytes
        self._mmap[self._value_offset(layer, token):self._value_offset(layer, token) + self.vector_size] = value_bytes
        self._write_scales(self._key_scale_offset(layer, token), key_scales)
        self._write_scales(self._value_scale_offset(layer, token), value_scales)

    def read_window(self, layer, end_token, window_size=2048, dequantize=True):
        """Read a sequential active KV window ending at end_token.

        Returns (start_token, keys, values). With dequantize=True, keys and
        values are nested Python lists shaped [tokens][kv_heads][head_dim].
        With dequantize=False, raw signed-byte windows and scale lists are
        returned to avoid Python float expansion.
        """

        self._check_layer(layer)
        if end_token < 0:
            return 0, [], []

        capped_end = min(int(end_token), self.ctx_size - 1)
        start = max(0, capped_end - int(window_size) + 1)
        count = capped_end - start + 1
        byte_count = count * self.vector_size
        scale_count = count * self.kv_heads

        key_offset = self._key_offset(layer, start)
        value_offset = self._value_offset(layer, start)
        key_scale_offset = self._key_scale_offset(layer, start)
        value_scale_offset = self._value_scale_offset(layer, start)

        key_raw = self._mmap[key_offset:key_offset + byte_count]
        value_raw = self._mmap[value_offset:value_offset + byte_count]
        key_scales = self._read_scales(key_scale_offset, scale_count)
        value_scales = self._read_scales(value_scale_offset, scale_count)

        if not dequantize:
            return start, (key_raw, key_scales), (value_raw, value_scales)

        keys = self._dequantize_window(key_raw, key_scales, count)
        values = self._dequantize_window(value_raw, value_scales, count)
        return start, keys, values

    def read_token(self, layer, token, dequantize=True):
        """Read a single token from the cache."""

        start, keys, values = self.read_window(layer, token, window_size=1, dequantize=dequantize)
        if not dequantize:
            return start, keys, values
        return start, keys[0], values[0]

    def _quantize_vectors(self, vectors):
        raw = bytearray(self.vector_size)
        scales = []
        cursor = 0

        for vector in vectors:
            if len(vector) != self.head_dim:
                raise ValueError("each key/value vector must have head_dim elements")

            max_abs = max((abs(float(value)) for value in vector), default=0.0)
            scale = max_abs / 127.0 if max_abs else 1.0
            scales.append(scale)

            for value in vector:
                q_value = int(round(float(value) / scale)) if scale else 0
                if q_value > 127:
                    q_value = 127
                elif q_value < -127:
                    q_value = -127
                raw[cursor] = q_value & 0xff
                cursor += 1

        return bytes(raw), scales

    def _dequantize_window(self, raw, scales, token_count):
        signed = struct.unpack("%db" % len(raw), raw) if raw else ()
        out = []
        cursor = 0

        for token_index in range(token_count):
            token = []
            for head in range(self.kv_heads):
                scale = scales[(token_index * self.kv_heads) + head]
                vector = []
                for _ in range(self.head_dim):
                    vector.append(signed[cursor] * scale)
                    cursor += 1
                token.append(vector)
            out.append(token)

        return out

    def _write_scales(self, offset, scales):
        self._mmap[offset:offset + (len(scales) * 4)] = struct.pack("<%df" % len(scales), *scales)

    def _read_scales(self, offset, count):
        if count == 0:
            return []
        data = self._mmap[offset:offset + (count * 4)]
        return list(struct.unpack("<%df" % count, data))

    def _check_layer(self, layer):
        if layer < 0 or layer >= self.num_layers:
            raise IndexError("layer out of range")

    def _check_token(self, token):
        if token < 0 or token >= self.ctx_size:
            raise IndexError("token out of range")
