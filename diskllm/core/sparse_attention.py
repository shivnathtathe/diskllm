"""Sliding-window sparse attention over mmap-backed KV cache."""

import math


class SlidingWindowAttention:
    """Reference sliding-window attention implementation.

    This intentionally uses Python lists and the standard library so it can be
    used as a correctness/reference path without NumPy or torch. Real model
    inference should use an optimized backend for matrix math.
    """

    def __init__(self, window_size=2048):
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = int(window_size)

    def active_range(self, position):
        if position < 0:
            return 0, 0
        end = int(position) + 1
        start = max(0, end - self.window_size)
        return start, end

    def attend(self, query, keys, values):
        """Compute single-head scaled dot-product attention.

        query is [head_dim]. keys and values are [tokens][head_dim]. Only the
        newest window_size entries are used, keeping work flat over long ctx.
        """

        if not keys:
            return [0.0 for _ in query]

        active_keys = keys[-self.window_size:]
        active_values = values[-self.window_size:]
        scale = 1.0 / math.sqrt(len(query)) if query else 1.0
        scores = [self._dot(query, key) * scale for key in active_keys]
        weights = self._softmax(scores)
        output = [0.0 for _ in active_values[0]]

        for weight, value in zip(weights, active_values):
            for index, item in enumerate(value):
                output[index] += weight * item

        return output

    def attend_multihead(self, queries, keys, values):
        """Compute attention for each KV head.

        queries is [heads][head_dim]; keys and values are
        [tokens][heads][head_dim]. Returns [heads][head_dim].
        """

        if not keys:
            return [[0.0 for _ in query] for query in queries]

        outputs = []
        for head, query in enumerate(queries):
            head_keys = [token[head] for token in keys[-self.window_size:]]
            head_values = [token[head] for token in values[-self.window_size:]]
            outputs.append(self.attend(query, head_keys, head_values))
        return outputs

    def attend_from_store(self, query, kv_store, layer, position):
        """Read the active window from a MMapKVStore and attend over it."""

        _, keys, values = kv_store.read_window(layer, position, self.window_size, dequantize=True)
        if query and isinstance(query[0], (list, tuple)):
            return self.attend_multihead(query, keys, values)
        return self.attend(query, [token[0] for token in keys], [token[0] for token in values])

    def _dot(self, left, right):
        return sum(float(a) * float(b) for a, b in zip(left, right))

    def _softmax(self, scores):
        max_score = max(scores)
        exp_scores = [math.exp(score - max_score) for score in scores]
        total = sum(exp_scores)
        if total == 0.0:
            return [1.0 / len(scores) for _ in scores]
        return [score / total for score in exp_scores]
