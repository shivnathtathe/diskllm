import pytest

from diskllm.core.kv_store import MMapKVStore


def test_mmap_kv_store_round_trip(tmp_path):
    path = tmp_path / "kv.mmap"
    keys = [[1.0, -1.0], [0.5, -0.5]]
    values = [[0.25, -0.25], [0.125, -0.125]]

    with MMapKVStore(path, num_layers=1, ctx_size=4, kv_heads=2, head_dim=2) as store:
        store.write_token(layer=0, token=1, keys=keys, values=values)
        start, read_keys, read_values = store.read_token(layer=0, token=1)

    assert start == 1
    assert read_keys[0][0] == pytest.approx(1.0, rel=0.02)
    assert read_keys[0][1] == pytest.approx(-1.0, rel=0.02)
    assert read_values[1][0] == pytest.approx(0.125, rel=0.02)
    assert path.exists()


def test_mmap_kv_store_validates_dimensions(tmp_path):
    with pytest.raises(ValueError):
        MMapKVStore(tmp_path / "bad.mmap", num_layers=0, ctx_size=1, kv_heads=1, head_dim=1)
