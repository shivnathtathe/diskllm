"""Background layer prefetcher for sequential mmap reads."""

import threading


class LayerPrefetcher:
    """Prefetch layer payloads on a background thread.

    loader must provide load_layer(index). This class keeps a small in-memory
    cache of prefetched layers so compute for layer N can overlap reads for
    layer N+1.
    """

    def __init__(self, loader, max_prefetch=1):
        if max_prefetch <= 0:
            raise ValueError("max_prefetch must be positive")
        self.loader = loader
        self.max_prefetch = int(max_prefetch)
        self._condition = threading.Condition()
        self._requested = []
        self._cache = {}
        self._errors = {}
        self._closed = False
        self._thread = threading.Thread(target=self._worker, name="diskllm-prefetch", daemon=True)
        self._thread.start()

    def prefetch(self, layer_index):
        with self._condition:
            if self._closed or layer_index in self._cache or layer_index in self._requested:
                return
            self._requested.append(layer_index)
            self._condition.notify()

    def get(self, layer_index):
        """Return a prefetched layer, loading synchronously on cache miss."""

        with self._condition:
            if layer_index in self._errors:
                raise self._errors.pop(layer_index)
            if layer_index in self._cache:
                return self._cache.pop(layer_index)
            if layer_index in self._requested:
                while layer_index not in self._cache and layer_index not in self._errors and not self._closed:
                    self._condition.wait()
                if layer_index in self._errors:
                    raise self._errors.pop(layer_index)
                if layer_index in self._cache:
                    return self._cache.pop(layer_index)

        return self.loader.load_layer(layer_index)

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join(timeout=1.0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _worker(self):
        while True:
            with self._condition:
                while not self._requested and not self._closed:
                    self._condition.wait()
                if self._closed:
                    return
                layer_index = self._requested.pop(0)

            try:
                layer = self.loader.load_layer(layer_index)
                with self._condition:
                    self._cache[layer_index] = layer
                    while len(self._cache) > self.max_prefetch:
                        oldest = sorted(self._cache)[0]
                        if oldest == layer_index and len(self._cache) == 1:
                            break
                        self._cache.pop(oldest, None)
                    self._condition.notify_all()
            except Exception as exc:
                with self._condition:
                    self._errors[layer_index] = exc
                    self._condition.notify_all()
