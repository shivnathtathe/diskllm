"""Memory-mapped GGUF tensor/layer loader."""

import mmap
import os

from diskllm.models.gguf_parser import GGUFParser


class MMapModelLoader:
    """Load GGUF tensors through mmap without copying full model into RAM."""

    def __init__(self, model_path):
        self.model_path = os.path.abspath(model_path)
        self._file = open(self.model_path, "rb")
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.parser = GGUFParser(self._mmap)
        self.header = self.parser.parse()
        self.tensors = self.header["tensors"]

    def close(self):
        self._mmap.close()
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def tensor(self, name, copy=False):
        info = self.tensors[name]
        start = info["data_offset"]
        end = start + info["nbytes"]
        view = memoryview(self._mmap)[start:end]
        if copy:
            data = bytes(view)
            view.release()
            return data
        return view

    def tensor_info(self, name):
        return dict(self.tensors[name])

    def layer_tensor_names(self, layer_index):
        prefix = "blk.%d." % int(layer_index)
        return sorted(name for name in self.tensors if name.startswith(prefix))

    def load_layer(self, layer_index):
        """Return memoryviews for all tensors belonging to a transformer block."""

        layer = {}
        for name in self.layer_tensor_names(layer_index):
            layer[name] = self.tensor(name, copy=True)
        if not layer:
            raise KeyError("no tensors found for layer %s" % layer_index)
        return layer

    def layer_count(self):
        max_layer = -1
        for name in self.tensors:
            if not name.startswith("blk."):
                continue
            parts = name.split(".")
            if len(parts) > 2 and parts[1].isdigit():
                max_layer = max(max_layer, int(parts[1]))
        return max_layer + 1
