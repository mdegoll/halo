"""Regression cases for the streamed Parquet bake and atomic publication."""

import json
from dataclasses import replace
from threading import Event, current_thread
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_from_disk

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS
from halo.data.preprocessed import packed_parquet
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from halo.model_loading import tokenizer_backend
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_config, load_cached_tokenizer


@pytest.fixture
def bake(tmp_path, monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    model = tmp_path / "model"
    tokenizer.save_pretrained(model)
    load_cached_config(QWEN3_0_6B).save_pretrained(model)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("RAYON_NUM_THREADS", "2")
    source = tmp_path / "source.parquet"
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", text_field="body", pack_sequences=True, max_length=32, num_proc=2
    )

    def run(table, stream=True, **settings):
        monkeypatch.setenv("HALO_STREAM_PACKED_TEXT", str(int(stream)))
        pq.write_table(table, source, row_group_size=91)
        output = tmp_path / ("stream" if stream else "mask")
        args = PrepareDatasetArguments(input=str(source), output=str(output), overwrite=True)
        run_dataset_preparation(args, replace(config, **settings))
        stamp = json.loads((output / "metadata.json").read_text())
        del stamp["created_at"]
        return load_from_disk(str(output))["train"], stamp

    return run


@pytest.mark.parametrize(
    ("strategy", "append_eos"),
    [("bfd", True), ("bfd", False), ("bfd_split", False), ("bfd_split", True), ("wrapped", True), ("wrapped", False)],
)
def test_stream_preserves_filtered_pack_boundaries(bake, strategy, append_eos, monkeypatch):
    monkeypatch.setattr(packed_parquet, "_WINDOW_BYTES", 32 << 10)
    rows = ["", None, "  ", "a" * 500, "文🌞", "a<|endoftext|>b", "abc\n", "hello"] * (PACK_BATCH_ROWS // 2)
    column_type = pa.large_string() if strategy == "wrapped" else pa.string()
    table = pa.table({"body": pa.array(rows, type=column_type), "discard": range(len(rows))})
    settings = {"packing_strategy": strategy, "append_eos": append_eos}
    reference, stamp = bake(table, stream=False, **settings)
    actual, actual_stamp = bake(table, **settings)
    assert actual_stamp == stamp
    assert actual.features == reference.features
    assert actual.data.table.equals(reference.data.table)


def test_rejected_input_keeps_previous_output(bake, tmp_path):
    previous, _ = bake(pa.table({"body": ["keep me"]}))
    with pytest.raises(ValueError, match="Every example"):
        bake(pa.table({"body": ["", None]}))
    with pytest.raises(ValueError, match="image"):
        bake(pa.table({"body": ["hello"], "image": ["unclaimed"]}))
    with pytest.raises(ValueError, match="HALO_STREAM_PACKED_TEXT"):
        bake(pa.table({"body": ["unpacked"]}), pack_sequences=False)
    assert load_from_disk(str(tmp_path / "stream"))["train"].to_dict() == previous.to_dict()


def test_stream_rejects_an_incompatible_encoder(bake, monkeypatch):
    class WrongEncoder:
        def __init__(self, tokenizer):
            pass

        def encode_batch(self, texts, *, parallel):
            return self

        def to_list(self):
            return [[-1]]

    monkeypatch.setattr(tokenizer_backend.gigatoken, "Tokenizer", WrongEncoder)
    with pytest.raises(ValueError, match="Native encoding disagrees"):
        bake(pa.table({"body": ["must fail the probes"]}))


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_pack_keeps_source_order_when_second_batch_finishes_first(monkeypatch, strategy):
    second_done = Event()
    monkeypatch.setattr(packed_parquet, "PACK_BATCH_ROWS", 2)
    monkeypatch.setattr(packed_parquet, "resolve_map_num_proc", lambda requested: requested)
    config = PreprocessingConfig(
        model_name_or_path="unused", mode="text", pack_sequences=True, packing_strategy=strategy, num_proc=2
    )

    def pack(table, length, strategy):
        if table["input_ids"][0].as_py() == [1]:
            assert second_done.wait(timeout=10)
        else:
            second_done.set()
        return table

    monkeypatch.setattr(packed_parquet, "pack_bfd" if strategy == "bfd" else "pack_document_batch", pack)
    documents = pa.array([[1], [2], [3], [4]], type=pa.list_(pa.int32()))
    packed = list(packed_parquet._pack_windows(iter([documents]), config, count=4))
    assert pa.concat_tables(packed)["input_ids"].to_pylist() == documents.to_pylist()


@pytest.mark.parametrize("failure", ["read", "write"])
@pytest.mark.parametrize("workers", [1, 2])
def test_input_reader_stops_before_bake_returns_on_error(monkeypatch, tmp_path, failure, workers):
    """A failed writer must not leave a thread reading the caller's Parquet file."""
    threads = []
    batch = pa.record_batch({"body": ["a", "b"]})
    encoded = pa.array([[1], [2]], type=pa.list_(pa.int32()))

    def batches(**kwargs):
        for index in range(16):
            threads.append(current_thread())
            if failure == "read" and index == 1:
                raise OSError("read failed")
            yield batch

    def sink(tables, output):
        for _ in tables:
            if failure == "write":
                raise OSError("write failed")
        pytest.fail("the reader error should have propagated")

    source = SimpleNamespace(schema_arrow=batch.schema, metadata=SimpleNamespace(num_rows=32), iter_batches=batches)
    config = PreprocessingConfig(
        model_name_or_path="unused", mode="text", text_field="body", pack_sequences=True, num_proc=workers
    )
    monkeypatch.setattr(packed_parquet, "PACK_BATCH_ROWS", 2)
    monkeypatch.setattr(packed_parquet, "resolve_map_num_proc", lambda requested: requested)
    monkeypatch.setattr(packed_parquet, "build_document_encoder", lambda tokenizer: object())
    monkeypatch.setattr(packed_parquet, "_encode", lambda *args, **kwargs: encoded)
    monkeypatch.setattr(packed_parquet, "_save_train", sink)
    with pytest.raises(OSError, match=f"{failure} failed") as exc:
        packed_parquet.bake_packed_parquet(source, SimpleNamespace(eos_token_id=0), config, str(tmp_path))
    # Keep the traceback live. Garbage collection must not be responsible for draining the reader.
    assert exc.value.__traceback__ is not None
    assert threads and len(set(threads)) == 1
    if workers == 1:
        assert threads[0] is current_thread()
    else:
        assert not threads[0].is_alive()
    assert len(threads) < 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
