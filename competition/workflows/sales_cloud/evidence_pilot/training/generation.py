"""Capture the public answer and native token stream from the pinned Inkling release."""

import time
from pathlib import Path

import torch

from competition.workflows.responders import _inkling_text
from competition.workflows.sales_cloud.authority_review.engine import Arms
from competition.workflows.sales_cloud.investigation.generation import public_prefix
from halo.data.chat_render import tokenize_rendered

from .runner import LIMIT, MODEL, REVISION, SEED, digest, encode


class Predictor(Arms):
    def __init__(self, adapter=None):
        super().__init__(adapter)
        self.identity = None
        if adapter is not None:
            adapter = Path(adapter)
            self.identity = {
                name: digest((adapter / name).read_bytes())
                for name in ("adapter_config.json", "adapter_model.safetensors")
            }
            self.attach()

    def predict(self, row):
        started = time.monotonic()
        prompt, header = public_prefix(self._tokenizer, row["messages"])
        tokens = tokenize_rendered(self._tokenizer, prompt, for_generation=True, return_token_type_ids=False)
        inputs = tokens.convert_to_tensors("pt", prepend_batch_axis=True).to(self._device)
        input_tokens = inputs["input_ids"].shape[-1]
        with torch.inference_mode(), torch.random.fork_rng(devices=[self._device]), torch.cuda.device(self._device):
            torch.cuda.manual_seed(SEED)
            ids = self._model.generate(
                **inputs,
                max_new_tokens=LIMIT,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                top_k=0,
                repetition_penalty=1.0,
                eos_token_id=self._stop,
                pad_token_id=self._pad,
                return_dict_in_generate=False,
            )[0, input_tokens:].tolist()
        raw = self._tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        closed = bool(ids and ids[-1] in self._stop)
        answer = _inkling_text(header + raw) if closed else ""
        status = "ok" if answer.strip() else ("no_public_text" if closed else "token_limit")
        return {
            "id": row["id"],
            "answer": answer,
            "raw": raw if "<|content_thinking|>" not in raw else None,
            "raw_sha256": digest(raw.encode()),
            "status": status,
            "model": MODEL,
            "revision": REVISION,
            "adapter": self.identity,
            "prompt_sha256": digest(encode(row["messages"]).encode()),
            "rendered_prompt_sha256": digest(prompt.encode()),
            "seed": SEED,
            "input_tokens": input_tokens,
            "generated_tokens": len(ids),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "gpu": self._gpu,
        }
