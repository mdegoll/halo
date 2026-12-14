"""Streamed BFD packing must preserve TRL document order and boundaries."""

import numpy as np
import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.preprocessed.document_packing import pack_bfd


@pytest.mark.parametrize("eos_id", [None, 0, 9999])
@pytest.mark.parametrize("limit", [1, 7, 32, 4096])
def test_bfd_matches_trl_on_sliced_chunks(limit, eos_id):
    rng = np.random.default_rng(731)
    lengths = [0, 1, limit - 1, limit, limit + 1, *rng.integers(0, 2 * limit, 99)]
    offsets = np.cumsum([0, *lengths], dtype=np.int32)
    tokens = np.arange(offsets[-1], dtype=np.int32)
    column = pa.ListArray.from_arrays(offsets, tokens)
    chunks = [column.slice(i, 13) for i in range(0, len(column), 13)]
    actual = pack_bfd(pa.table({"input_ids": pa.chunked_array(chunks)}), limit, eos_id)
    if eos_id is not None:
        tokens = np.insert(tokens, offsets[1:], eos_id)
        offsets += np.arange(len(offsets))
    reference = _pack_bfd(pa.table({"input_ids": pa.ListArray.from_arrays(offsets, tokens)}), limit)
    assert actual.equals(reference)


def test_equal_capacity_bins_reuse_oldest_first():
    rows = [[i] * size for i, size in enumerate([8, 7, 6, 6, 4, 4, 3, 3])]
    packed = pack_bfd(pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))}), 7)
    assert packed["input_ids"].to_pylist() == [
        [0] * 7,
        [1] * 7,
        [2] * 6,
        [3] * 6,
        [4] * 4 + [6] * 3,
        [5] * 4 + [7] * 3,
    ]
    assert packed["seq_lengths"].to_pylist() == [[7], [7], [6], [6], [4, 3], [4, 3]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
