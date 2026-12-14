"""Best-fit decreasing packing for streamed text documents."""

from bisect import bisect_left, insort
from collections import deque
from itertools import chain, pairwise

import numpy as np
import pyarrow as pa


def _bins(lengths: list[int], seq_length: int) -> list[list[int]]:
    # TRL breaks ties by input order for equal lengths and by FIFO for equal remaining space.
    spaces = []
    available = {}
    bins = []
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        length = lengths[index]
        pos = bisect_left(spaces, length)
        if pos == len(spaces):
            bucket = []
            bins.append(bucket)
            space = seq_length
        else:
            space = spaces[pos]
            bucket = available[space].popleft()
            if not available[space]:
                del available[space]
                spaces.pop(pos)
        bucket.append(index)
        space -= length
        if space:
            if space not in available:
                insort(spaces, space)
                available[space] = deque()
            available[space].append(bucket)
    return bins


def pack_bfd(documents: pa.Table, seq_length: int, eos_id: int | None = None) -> pa.Table:
    """Pack one retained int32 document batch, optionally appending EOS before truncation."""
    if seq_length < 1:
        raise ValueError("seq_length must be positive.")
    eos = None if eos_id is None else np.array([eos_id], dtype=np.int32)
    pieces = []
    lengths = []
    for chunk in documents["input_ids"].chunks:
        if chunk.null_count or chunk.type != pa.list_(pa.int32()):
            raise ValueError("The text packer requires non-null list<int32> documents.")
        values = chunk.values.to_numpy()
        for start, end in pairwise(chunk.offsets.to_pylist()):
            if start == end and eos is None:
                continue
            row = values[start : min(end, start + seq_length)]
            append = eos is not None and len(row) < seq_length
            pieces.append((row, eos) if append else (row,))
            lengths.append(len(row) + append)

    bins = _bins(lengths, seq_length)
    order = list(chain.from_iterable(bins))
    # Gather once from the original Arrow buffers, including slices with nonzero starting offsets.
    tokens = np.concatenate([part for i in order for part in pieces[i]]) if order else np.empty(0, dtype=np.int32)
    sizes = np.array([lengths[i] for i in order], dtype=np.int32)
    boundaries = np.cumsum([0, *map(len, bins)], dtype=np.int32)
    offsets = np.cumsum(np.r_[0, sizes], dtype=np.int64)[boundaries]
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), tokens),
            "seq_lengths": pa.ListArray.from_arrays(boundaries, sizes),
        }
    )
