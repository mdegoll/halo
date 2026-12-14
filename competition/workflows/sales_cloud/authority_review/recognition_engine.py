"""Read the six next-token scores at Inkling's native public answer boundary."""

from os.path import commonprefix

import torch
import transformers

from competition.workflows.sales_cloud.authority_review.engine import Arms
from competition.workflows.sales_cloud.policy_cases.panel import digest
from halo.data.chat_render import render_chat_template, tokenize_rendered

LABELS = "ABCDEF"


def render_labels(tokenizer, messages):
    """Return the public prefix and its token IDs, followed by the six one-token answer IDs in A–F order."""
    if len(messages) != 1 or set(messages[0]) != {"role", "content"} or messages[0]["role"] != "user":
        raise ValueError("A recognition item requires exactly one user message")
    content = messages[0]["content"]
    if not isinstance(content, str) or not content.strip() or "<|" in content:
        raise ValueError("The user message must be plain text without native chat markers")
    user = render_chat_template(tokenizer, messages, reasoning_effort="none")
    completions = {
        label: render_chat_template(
            tokenizer, [*messages, {"role": "assistant", "content": label}], reasoning_effort="none"
        )
        for label in ("", *LABELS)
    }
    blank = completions[""]
    prefix = commonprefix([blank, completions["A"]])
    closing = blank[len(prefix) :]
    if (
        prefix != user + "<|message_model|><|content_text|>"
        or closing != "<|end_message|><|content_model_end_sampling|>"
    ):
        raise ValueError("The pinned template did not open and close one empty public assistant turn")
    prefix_ids = tokenize_rendered(tokenizer, prefix, for_generation=True)["input_ids"]
    blank_ids = tokenize_rendered(tokenizer, blank, for_generation=True)["input_ids"]
    count = len(prefix_ids)
    if not count or blank_ids[:count] != prefix_ids or len(blank_ids) <= count:
        raise ValueError("The native answer boundary changed when tokenized in its closed turn")
    label_ids = []
    for label in LABELS:
        text = completions[label]
        ids = tokenize_rendered(tokenizer, text, for_generation=True)["input_ids"]
        if (
            text != prefix + label + closing
            or len(ids) != len(blank_ids) + 1
            or ids[:count] != prefix_ids
            or ids[count + 1 :] != blank_ids[count:]
            or tokenizer.decode([ids[count]], clean_up_tokenization_spaces=False) != label
        ):
            raise ValueError(f"Label {label} must add one token at the public answer boundary")
        label_ids.append(ids[count])
    if len(set(label_ids)) != len(LABELS):
        raise ValueError("Every choice needs a distinct answer token")
    return prefix, prefix_ids, label_ids


class RecognitionArms(Arms):
    def score(self, messages):
        if self._model is None:
            raise RuntimeError("An incomplete adapter load requires a fresh base")
        prefix, prefix_ids, label_ids = render_labels(self._tokenizer, messages)
        with torch.inference_mode():
            inputs = torch.tensor([prefix_ids], device=self._device)
            scores = self._model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[0, -1, label_ids]
            selected = scores.to(device="cpu", dtype=torch.float64)
            logps = selected.log_softmax(dim=0)
        if not torch.isfinite(selected).all() or not torch.isfinite(logps).all():
            raise ValueError("Inkling returned non-finite choice scores")
        return {
            "rendered_prompt_sha256": digest(prefix.encode()),
            "input_tokens": len(prefix_ids),
            "label_ids": label_ids,
            "logits": selected.tolist(),
            "logps": logps.tolist(),
            "gpu": self._gpu,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        }
