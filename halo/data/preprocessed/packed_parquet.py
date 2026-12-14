"""Stream one Parquet text column into the packed train split of a local dataset."""

import json
import logging
import os
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset
from datasets import config as datasets_config
from datasets.fingerprint import generate_fingerprint

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, pack_document_batch, resolve_map_num_proc
from halo.data.preprocessed.document_packing import pack_bfd
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import build_bake_metadata
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.preprocessed.tokenization import report_tokenization_rejections
from halo.data.sources.paths import METADATA_FILE
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import build_document_encoder

try:
    import awkward as ak
except ImportError:  # Installed with the optional Gigatoken backend.
    ak = None

logger = logging.getLogger(__name__)

# Bound the queued work by text bytes as well as row count. A single long document stays intact.
_WINDOW_BYTES = 8 << 20


def _windows(batch: pa.RecordBatch) -> Iterator[pa.Array]:
    if batch.nbytes > _WINDOW_BYTES and len(batch) > 1:
        middle = len(batch) // 2
        yield from _windows(batch.slice(0, middle))
        yield from _windows(batch.slice(middle))
    else:
        yield batch.column(0)


def _encode(
    text: pa.Array, encoder, eos_id: int | None, parallel: bool | None, *, defer_eos: bool = False
) -> pa.ListArray:
    if text.null_count or pc.any(pc.equal(text, "")).as_py():
        text = text.filter(pc.not_equal(text, ""))
    if not len(text):
        return pa.array([], type=pa.list_(pa.int32()))
    # Gigatoken expects 64-bit offsets. The cast keeps the UTF-8 buffer and widens only the offsets.
    documents = ak.drop_none(ak.from_arrow(text.cast(pa.large_string())))
    encoded = encoder.encode_batch(documents, parallel=parallel).layout
    offsets = np.asarray(encoded.offsets)
    tokens = np.asarray(encoded.content.data)
    if len(offsets) != len(documents) + 1 or offsets[-1] != len(tokens):
        raise ValueError("The native encoder returned inconsistent document offsets.")
    if eos_id is None:
        offsets = np.unique(offsets)
    elif not defer_eos:
        tokens = np.insert(tokens, offsets[1:], eos_id)
        offsets = offsets + np.arange(len(offsets))
    return pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(tokens, type=pa.int32()))


def _prefetch(batches: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
    # Only this thread touches the reader. Keep one extra input batch in flight.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, batches, None)
        while (batch := pending.result()) is not None:
            pending = pool.submit(next, batches, None)
            yield batch


def _encoded_windows(batches: Iterator[pa.RecordBatch], config: PreprocessingConfig, encoder, eos_id: int | None):
    workers = resolve_map_num_proc(config.num_proc)
    # Rayon shares one pool across calls. Let Gigatoken disable it in a forked child.
    native_threads = int(os.environ.get("RAYON_NUM_THREADS") or 0) or available_cpu_count()
    parallel = None if 1 < native_threads <= workers else False
    readers = min(2, workers) if parallel is None else workers
    pending = deque()
    with ThreadPoolExecutor(max_workers=readers) as pool:
        for batch in batches:
            for window in _windows(batch):
                pending.append(
                    pool.submit(_encode, window, encoder, eos_id, parallel, defer_eos=config.packing_strategy == "bfd")
                )
                if len(pending) >= readers * 2:
                    yield pending.popleft().result()
        for future in pending:
            yield future.result()


def _document_batches(windows: Iterator[pa.ListArray], config: PreprocessingConfig, count: int) -> Iterator[pa.Table]:
    # TRL cuts batches after filtering. A rejected row changes every later batch boundary.
    kept = 0
    pieces = []
    for window in windows:
        while len(window):
            size = min(len(window), PACK_BATCH_ROWS - kept % PACK_BATCH_ROWS)
            pieces.append(window.slice(0, size))
            window = window.slice(size)
            kept += size
            if kept % PACK_BATCH_ROWS == 0:
                yield pa.table({"input_ids": pa.chunked_array(pieces)})
                pieces.clear()
    report_tokenization_rejections(count, kept, config, "train")
    if not kept:
        raise ValueError("Cannot pack the train split: it has no rows.")
    if pieces:
        yield pa.table({"input_ids": pa.chunked_array(pieces)})


def _pack_windows(
    windows: Iterator[pa.ListArray], config: PreprocessingConfig, count: int, eos_id: int | None = None
) -> Iterator[pa.Table]:
    def pack(batch: pa.Table) -> pa.Table:
        if config.packing_strategy == "bfd":
            return pack_bfd(batch, config.max_length, eos_id)
        return pack_document_batch(batch, config.max_length, config.packing_strategy)

    batches = _document_batches(windows, config, count)
    if resolve_map_num_proc(config.num_proc) == 1:
        for batch in batches:
            yield pack(batch)
        return
    # Each map batch is independent. Drain futures in source order and hold at most two batches.
    pending = deque()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for batch in batches:
            pending.append(pool.submit(pack, batch))
            if len(pending) == 2:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def _save_train(tables: Iterator[pa.Table], output: Path) -> Dataset:
    train = output / "train"
    train.mkdir(parents=True)
    path = train / "data-00000-of-00001.arrow"
    first = next(tables)
    with pa.ipc.new_stream(str(path), first.schema) as writer:
        writer.write_table(first)
        for table in tables:
            writer.write_table(table)
    # save_to_disk would copy every token again. Describe the finished Arrow stream in datasets' on-disk format.
    dataset = Dataset.from_file(str(path))
    dataset.info.write_to_directory(str(train))
    state = {
        "_data_files": [{"filename": path.name}],
        "_fingerprint": generate_fingerprint(dataset),
        "_split": None,
        "_format_type": None,
        "_format_columns": None,
        "_format_kwargs": {},
        "_output_all_columns": False,
    }
    (train / datasets_config.DATASET_STATE_JSON_FILENAME).write_text(json.dumps(state))
    (output / datasets_config.DATASETDICT_JSON_FILENAME).write_text(json.dumps({"splits": ["train"]}))
    return dataset


def bake_packed_parquet(source: pq.ParquetFile, tokenizer, config: PreprocessingConfig, output_dir: str) -> None:
    """Write a staged, unsharded train split and its standard preprocessing metadata."""
    field_type = source.schema_arrow.field(config.text_field).type
    if not (pa.types.is_string(field_type) or pa.types.is_large_string(field_type)):
        raise ValueError(f"Streaming requires a string text column, got {field_type} for {config.text_field!r}.")
    encoder = build_document_encoder(tokenizer)
    eos_id = tokenizer.eos_token_id if config.append_eos else None
    batches = source.iter_batches(batch_size=PACK_BATCH_ROWS, columns=[config.text_field], use_threads=False)
    # Stop all readers before the caller closes the Parquet file, even on a failed write.
    with ExitStack() as stack:
        if resolve_map_num_proc(config.num_proc) > 1:
            batches = stack.enter_context(closing(_prefetch(batches)))
        windows = stack.enter_context(closing(_encoded_windows(batches, config, encoder, eos_id)))
        tables = stack.enter_context(closing(_pack_windows(windows, config, source.metadata.num_rows, eos_id)))
        train = _save_train(tables, Path(output_dir))
    stamp = build_bake_metadata({"train": train}, tokenizer, config, None)
    write_stamped_sidecar(str(Path(output_dir) / METADATA_FILE), stamp)
    logger.info("Streamed %d Parquet records into %d packed training rows.", source.metadata.num_rows, len(train))
