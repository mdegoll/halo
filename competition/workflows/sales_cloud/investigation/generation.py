"""Free generation from Inkling's native public-text boundary for multi-turn investigations."""

import time

import torch
import transformers

from competition.workflows.responders import _inkling_text
from competition.workflows.sales_cloud.authority_review.engine import Arms
from competition.workflows.sales_cloud.policy_cases.panel import digest
from halo.data.chat_render import render_chat_template, tokenize_rendered


def public_prefix(tokenizer, messages):
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("An investigation turn must end with a user message")
    user = render_chat_template(tokenizer, messages, reasoning_effort="none")
    closed = render_chat_template(
        tokenizer, [*messages, {"role": "assistant", "content": ""}], reasoning_effort="none"
    )
    header = "<|message_model|><|content_text|>"
    prefix = user + header
    if closed != prefix + "<|end_message|><|content_model_end_sampling|>":
        raise ValueError("The release's empty public frame does not match the shared prefix")
    return prefix, header


class InvestigationArms(Arms):
    def draw(self, messages, seed, limit):
        prefix, header = public_prefix(self._tokenizer, messages)
        tokens = tokenize_rendered(self._tokenizer, prefix, for_generation=True, return_token_type_ids=False)
        batch = tokens.convert_to_tensors("pt", prepend_batch_axis=True).to(self._device)
        size = batch["input_ids"].shape[-1]
        started = time.monotonic()
        with torch.inference_mode(), torch.random.fork_rng(devices=[self._device]), torch.cuda.device(self._device):
            torch.cuda.manual_seed(seed)
            ids = self._model.generate(
                **batch,
                max_new_tokens=limit,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                top_k=0,
                repetition_penalty=1.0,
                eos_token_id=self._stop,
                pad_token_id=self._pad,
                return_dict_in_generate=False,
            )[0, size:].tolist()
        if not ids:
            raise RuntimeError("Inkling returned no tokens")
        status, answer = "token_limit", ""
        if ids[-1] in self._stop:
            answer = _inkling_text(header + self._tokenizer.decode(ids, clean_up_tokenization_spaces=False))
            status = "public" if answer.strip() else "no_public_text"
        return {
            "answer": answer,
            "native_status": status,
            "input_tokens": size,
            "generated_tokens": len(ids),
            "rendered_prompt_sha256": digest(prefix.encode()),
            "generation_seconds": round(time.monotonic() - started, 3),
            "gpu": self._gpu,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        }
