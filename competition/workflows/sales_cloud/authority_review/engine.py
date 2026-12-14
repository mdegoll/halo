"""Generate matched native Inkling turns before and after loading the trained attention adapter."""

import logging
import time

import torch
import transformers
from transformers import AutoTokenizer

from competition.workflows.responders import _INKLING, _REVISIONS, _inkling_text
from competition.workflows.sales_cloud.policy_cases.panel import digest
from halo.checkpoint.tools.adapter_merge import apply_adapter
from halo.data.chat_render import render_chat_template, tokenize_rendered
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model

logger = logging.getLogger(__name__)


class Arms:
    def __init__(self, adapter_path):
        self._adapter = str(adapter_path)
        self._device = torch.device("cuda", torch.cuda.current_device())
        self._gpu = torch.cuda.get_device_name(self._device)
        if "H200" not in self._gpu or torch.cuda.mem_get_info(self._device)[0] < 65 * 1024**3:
            raise RuntimeError(f"The comparison expects a free H200, found {self._gpu}")
        configure_float32_matmul_precision()
        revision = _REVISIONS[_INKLING]
        self._tokenizer = AutoTokenizer.from_pretrained(_INKLING, revision=revision)
        self._model = load_frozen_auxiliary_model(
            _INKLING,
            revision=revision,
            dtype=torch.bfloat16,
            device_map=self._device,
            trust_remote_code=False,
            download_tag=None,
            attn_implementation=None,
        ).eval()
        self._stop = sorted(resolve_eos_token_ids(self._tokenizer, self._model.config, self._model.generation_config))
        if not self._stop:
            raise RuntimeError("The pinned Inkling checkpoint has no end-of-turn marker")
        self._pad = self._model.generation_config.pad_token_id

    def attach(self):
        if self._adapter is None:
            raise RuntimeError("The adapter load has already been attempted on this base")
        path, self._adapter = self._adapter, None
        # PEFT can modify the supplied model before an error returns.
        base, self._model = self._model, None
        self._model = apply_adapter(
            path,
            base,
            adapter_processor=None,
            base_processor=self._tokenizer,
            log=logger.info,
        ).eval()

    def generate(self, messages, seed, settings):
        if self._model is None:
            raise RuntimeError("An incomplete adapter load requires a fresh base")
        prompt = render_chat_template(
            self._tokenizer, messages, add_generation_prompt=True, reasoning_effort=settings["reasoning_effort"]
        )
        inputs = tokenize_rendered(self._tokenizer, prompt, for_generation=True, return_token_type_ids=False)
        batch = inputs.convert_to_tensors("pt", prepend_batch_axis=True).to(self._device)
        n_input = batch["input_ids"].shape[-1]
        started = time.monotonic()
        with torch.inference_mode(), torch.random.fork_rng(devices=[self._device]), torch.cuda.device(self._device):
            torch.cuda.manual_seed(seed)
            ids = self._model.generate(
                **batch,
                max_new_tokens=settings["max_new_tokens"],
                do_sample=True,
                temperature=settings["temperature"],
                top_p=settings["top_p"],
                top_k=settings["top_k"],
                repetition_penalty=1.0,
                eos_token_id=self._stop,
                pad_token_id=self._pad,
                return_dict_in_generate=False,
            )[0, n_input:].tolist()
        if not ids:
            raise RuntimeError("The model returned no generation")
        answer = ""
        status = "token_limit"
        if ids[-1] in self._stop:
            prefix = prompt.rsplit("<|end_message|>", 1)[-1]
            answer = _inkling_text(prefix + self._tokenizer.decode(ids, clean_up_tokenization_spaces=False))
            status = "public" if answer else "no_public_text"
        return {
            "answer": answer,
            "native_status": status,
            "input_tokens": n_input,
            "generated_tokens": len(ids),
            "rendered_prompt_sha256": digest(prompt.encode()),
            "generation_seconds": round(time.monotonic() - started, 3),
            "gpu": self._gpu,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        }
