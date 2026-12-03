"""A full-sequence bake stores no ``labels`` column, and packed rows no ``attention_mask``, since every collator
derives both from ``input_ids``. Each collator batches the lean rows as it batched rows carrying them, with ``pad
!= eos`` and ``pad == eos``."""

import pytest
import torch
from datasets import Dataset
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling

from halo.data.collators.packing import DataCollatorWithFlattening, DataCollatorWithPacking
from halo.data.collators.padded import DataCollatorForCausalLMWithPadding
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_tokenizer

MODEL = "Qwen/Qwen3-0.6B"
MAX_LENGTH = 48
DOCUMENTS = [
    "Two plus two is four.",
    "The quick brown fox jumps over the lazy dog, then naps in the warm afternoon sun.",
    "Short.",
    "A longer document that keeps going so that a packed row has to hold it beside the others, "
    "and the batch has rows of different lengths to pad.",
]
CONVERSATIONS = [
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there."}],
    [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "Four."}],
]


@pytest.fixture(params=[False, True], ids=["pad!=eos", "pad==eos"])
def tokenizer(request):
    tokenizer = load_cached_tokenizer(MODEL)
    tokenizer.padding_side = "right"
    if request.param:
        tokenizer.pad_token = tokenizer.eos_token
    assert (tokenizer.pad_token_id == tokenizer.eos_token_id) == request.param
    return tokenizer


def _bake(tmp_path, monkeypatch, tokenizer, *, packed: bool, mode: str = "text") -> list[dict]:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    if mode == "text":
        corpus = Dataset.from_dict({"text": DOCUMENTS})
        knobs = {"mode": "text"}
    else:
        corpus = Dataset.from_dict({"prompt": CONVERSATIONS})
        knobs = {"conversation_field": "prompt"}
    config = PreprocessingConfig(
        model_name_or_path=MODEL,
        max_length=MAX_LENGTH,
        pack_sequences=packed,
        train_on_completions_only=False,
        num_proc=1,
        **knobs,
    )
    return [dict(row) for row in preprocess_dataset(corpus, tokenizer, config)["train"]]


def _collate(collator, rows: list[dict]) -> dict:
    return collator([dict(row) for row in rows])


def _assert_same_batches(collator, rows: list[dict]) -> None:
    """The lean rows against the same rows carrying a labels copy and an all-ones mask."""
    with_copy = [
        {**row, "labels": list(row["input_ids"]), "attention_mask": [1] * len(row["input_ids"])} for row in rows
    ]
    lean, baked = _collate(collator, rows), _collate(collator, with_copy)
    assert set(lean) == set(baked), f"{type(collator).__name__}: {sorted(lean)} vs {sorted(baked)}"
    for key, value in baked.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(lean[key], value), f"{type(collator).__name__} batches {key} differently"
        else:
            assert lean[key] == value, f"{type(collator).__name__} batches {key} differently"


@pytest.mark.parametrize("mode", ["text", "chat"])
def test_a_full_sequence_bake_stores_no_labels(tmp_path, monkeypatch, tokenizer, mode):
    for packed in (False, True):
        rows = _bake(tmp_path / f"{mode}-{packed}", monkeypatch, tokenizer, packed=packed, mode=mode)
        assert rows and all("labels" not in row for row in rows), f"{mode} packed={packed}: {sorted(rows[0])}"
        assert all(("attention_mask" in row) != packed for row in rows), f"{mode} packed={packed}: {sorted(rows[0])}"


@pytest.mark.parametrize(
    ("strategy", "append_eos", "workers"), [("bfd", True, 1), ("bfd_split", False, 2), ("wrapped", True, 1)]
)
def test_packed_text_matches_packing_standalone_token_ids(tmp_path, monkeypatch, strategy, append_eos, workers):
    tokenizer = word_level_tokenizer(["red", "blue"])
    # The leading rejections exhaust a writer batch at one worker and a whole shard at two.
    texts = [None] * 1000 + ["", "unknown", "  ", "red blue red blue red blue", "blue", "red"]
    corpus = Dataset.from_dict({"body": texts, "labels": [[99]] * len(texts)})
    config = PreprocessingConfig(
        model_name_or_path="local",
        mode="text",
        text_field="body",
        max_length=4,
        pack_sequences=True,
        packing_strategy=strategy,
        append_eos=append_eos,
        num_proc=workers,
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "standalone"))
    standalone = tokenize_dataset(corpus, tokenizer, config)
    ids = [[0], [], [2, 3, 2, 3, 2, 3], [3], [2]]
    ids = [doc + [tokenizer.eos_token_id] for doc in ids] if append_eos else [doc for doc in ids if doc]
    assert standalone.to_dict() == {"input_ids": ids, "attention_mask": [[1] * len(doc) for doc in ids]}
    expected = coordinated_pack(standalone, config.max_length, strategy, num_proc=1)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "packed"))
    tokenizer_call = type(tokenizer).__call__

    def encode_without_mask(self, *args, **kwargs):
        assert kwargs.get("return_attention_mask") is False
        return tokenizer_call(self, *args, **kwargs)

    monkeypatch.setattr(type(tokenizer), "__call__", encode_without_mask)
    actual = preprocess_dataset(corpus, tokenizer, config)["train"]
    assert set(actual.column_names) == {"input_ids", "seq_lengths"}
    assert actual.features == expected.features
    assert actual.to_dict() == expected.to_dict()


def test_packed_text_preserves_sparse_token_ids(tmp_path, monkeypatch):
    tokenizer = word_level_tokenizer()
    wide_id = 2**31
    monkeypatch.setattr(type(tokenizer), "__call__", lambda self, text, **kwargs: {"input_ids": [wide_id]})
    corpus = Dataset.from_dict({"text": ["wide"]})
    config = PreprocessingConfig(model_name_or_path="local", mode="text", pack_sequences=True, num_proc=1)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "standalone"))
    standalone = tokenize_dataset(corpus, tokenizer, config)
    expected = coordinated_pack(standalone, config.max_length, num_proc=1)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "packed"))
    actual = preprocess_dataset(corpus, tokenizer, config)["train"]

    assert expected.features["input_ids"].feature.dtype == "int64"
    assert actual.features == expected.features
    assert actual["input_ids"][0] == expected["input_ids"][0] == [wide_id, tokenizer.eos_token_id]


def test_packed_text_refuses_a_split_with_no_token_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    config = PreprocessingConfig(model_name_or_path="local", mode="text", pack_sequences=True, num_proc=1)
    tokenizer = word_level_tokenizer()
    tokenizer.eos_token = None
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        preprocess_dataset(Dataset.from_dict({"text": ["", None, "   "]}), tokenizer, config)


def test_packed_rows_batch_alike_with_and_without_the_copy(tmp_path, monkeypatch, tokenizer):
    """The packing collator, flattened as a dense run takes it and kept per row as PP takes it."""
    rows = _bake(tmp_path, monkeypatch, tokenizer, packed=True)
    assert any(len(row["seq_lengths"]) > 1 for row in rows), "a packed row must hold several documents"
    for flatten in (True, False):
        collator = DataCollatorWithPacking(tokenizer, emit_varlen_always=flatten)
        collator.flatten_to_single_row = flatten
        _assert_same_batches(collator, rows)


def test_unpacked_rows_batch_alike_with_and_without_the_copy(tmp_path, monkeypatch, tokenizer):
    """The CP padded collator, the padding-free one and TRL's own, which an unpacked full-sequence run takes."""
    rows = _bake(tmp_path, monkeypatch, tokenizer, packed=False)
    assert len({len(row["input_ids"]) for row in rows}) > 1, "rows of one length would pad nothing"
    for collator in (
        DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False, pad_to_multiple_of=2),
        DataCollatorWithFlattening(tokenizer=tokenizer),
        TRLDataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id),
    ):
        _assert_same_batches(collator, rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
