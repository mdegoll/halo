"""Local, seeded generation for the two workflow evaluations."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)

_QWEN = "Qwen/Qwen3-4B-Instruct-2507"
_INKLING = "thinkingmachines/Inkling-2-Mini"
_REVISIONS = {
    _QWEN: "cdbee75f17c01a7cc42f958dc650907174af0554",
    _INKLING: "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
}


class GeneratedTurn(NamedTuple):
    text: str | None
    input_tokens: int
    generated_tokens: int


def _inkling_text(reply: str) -> str:
    """Read the public text frames of one Inkling assistant turn; malformed turns yield an empty answer."""
    frames = reply.removesuffix("<|content_model_end_sampling|>").split("<|end_message|>")
    if frames.pop():
        return ""
    text = []
    for frame in frames:
        body = frame.removeprefix("<|message_model|>")
        channel, separator, value = body.partition("|>")
        if not separator or "<|" in value:
            return ""
        if channel == "<|content_text":
            text.append(value)
        elif channel != "<|content_thinking":
            return ""
    return "\n".join(text)


def _local_adapter(path: Path) -> Path:
    """Resolve an adapter directory or the newest completed checkpoint in a Halo training output."""
    if (path / "adapter_config.json").is_file():
        if re.fullmatch(r"checkpoint-\d+", path.name) and not (path / "trainer_state.json").is_file():
            raise ValueError(f"Training checkpoint {path} is incomplete")
        return path
    steps = []
    for entry in path.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", entry.name)
        if entry.is_dir() and match:
            steps.append((int(match[1]), entry))
    if not steps:
        raise FileNotFoundError(f"{path} holds neither adapter_config.json nor a training checkpoint")
    _, latest = max(steps)
    if not (latest / "trainer_state.json").is_file() or not (latest / "adapter_config.json").is_file():
        raise ValueError(f"The newest checkpoint {latest} is incomplete or holds no adapter")
    return latest


def _attention_for_device(model: str, capability: tuple[int, int]) -> str | None:
    # Halo's Blackwell default selects FA4. The Qwen worker on an RTX PRO 6000 uses SM120.
    return "sdpa" if model == _QWEN and capability == (12, 0) else None


def load_turn_generator(model: str, adapter: str | None) -> Callable[..., GeneratedTurn]:
    """Load the pinned model once and return terminated native turns. Loading and generation errors propagate."""
    if model not in _REVISIONS:
        raise ValueError(f"Choose one of the workflow base models: {', '.join(_REVISIONS)}")

    # The CLI also runs an oracle and prepares training rows on CPU without any model dependencies.
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from peft import PeftConfig  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.checkpoint.tools.adapter_merge import apply_adapter  # noqa: PLC0415
    from halo.data.chat_render import render_chat_template, tokenize_rendered  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415
    from halo.model_loading.dtype import configure_float32_matmul_precision  # noqa: PLC0415
    from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("Workflow model evaluation requires a CUDA GPU in the Halo image")
    revision = _REVISIONS[model]
    adapter_dir = None
    if adapter is not None:
        path = Path(adapter).expanduser()
        if path.is_dir():
            adapter_dir = str(_local_adapter(path))
        elif path.is_absolute() or adapter.startswith((".", "~")):
            raise FileNotFoundError(f"Adapter directory does not exist: {path}")
        else:
            adapter_dir = snapshot_download(
                adapter, allow_patterns=["adapter_config.json", "adapter_model.safetensors"]
            )
        config = PeftConfig.from_pretrained(adapter_dir)
        if config.base_model_name_or_path != model or config.revision not in (None, revision):
            raise ValueError(f"The adapter at {adapter} does not address the chosen base {model}@{revision}")

    device = torch.device("cuda", torch.cuda.current_device())
    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    network = load_frozen_auxiliary_model(
        model,
        revision=revision,
        dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=False,
        download_tag=None,
        attn_implementation=_attention_for_device(model, torch.cuda.get_device_capability(device)),
    )
    if adapter_dir is not None:
        network = apply_adapter(
            adapter_dir,
            network,
            adapter_processor=None,
            base_processor=tokenizer,
            log=logger.info,
        )
    network.eval()
    stop = sorted(resolve_eos_token_ids(tokenizer, network.config, network.generation_config))
    if not stop:
        raise ValueError(f"{model} specifies no end-of-turn token")
    pad = network.generation_config.pad_token_id
    if pad is None:
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop[0]

    def generate(messages: list[dict], *, tools=None, max_new_tokens: int, sample_seed: int) -> GeneratedTurn:
        prompt = render_chat_template(
            tokenizer, messages, add_generation_prompt=True, **({"tools": tools} if tools else {})
        )
        encoded = tokenize_rendered(tokenizer, prompt, for_generation=True, return_token_type_ids=False)
        inputs = encoded.convert_to_tensors("pt", prepend_batch_axis=True).to(device)
        with torch.inference_mode(), torch.random.fork_rng(devices=[device]), torch.cuda.device(device):
            torch.cuda.manual_seed(sample_seed)
            generated = network.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                top_k=0,
                repetition_penalty=1.0,
                eos_token_id=stop,
                pad_token_id=pad,
                return_dict_in_generate=False,
            )
        input_tokens = inputs["input_ids"].shape[-1]
        new_ids = generated[0, input_tokens:].tolist()
        if not new_ids or new_ids[-1] not in stop:
            text = None
        elif model == _INKLING:
            # The release can generate a thinking message before its text and can prefill the assistant header.
            prefix = prompt.rsplit("<|end_message|>", 1)[-1]
            text = prefix + tokenizer.decode(new_ids, clean_up_tokenization_spaces=False)
        else:
            text = tokenizer.decode(new_ids[:-1], clean_up_tokenization_spaces=False)
        return GeneratedTurn(text, input_tokens, len(new_ids))

    return generate


def load_responder(model: str, adapter: str | None, seed: int) -> Callable[[list[dict]], str]:
    """Read the public text of the pinned model with an optional local or Hub adapter."""
    generate = load_turn_generator(model, adapter)

    def respond(messages: list[dict]) -> str:
        # A longer interview on one case must not change the next case's sampled response.
        key = json.dumps([seed, messages], sort_keys=True, separators=(",", ":")).encode()
        sample_seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        turn = generate(messages, max_new_tokens=1024, sample_seed=sample_seed)
        if turn.text is None:
            return ""
        return _inkling_text(turn.text) if model == _INKLING else turn.text

    return respond
