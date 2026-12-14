"""Generate one first-turn answer with Halo's model loader and Inkling's native effort setting."""

import time

from competition.workflows.responders import _INKLING, _REVISIONS, _inkling_text
from competition.workflows.sales_cloud.policy_cases.panel import SETTINGS, digest


def load_generator():
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.chat_render import render_chat_template, tokenize_rendered  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415
    from halo.model_loading.dtype import configure_float32_matmul_precision  # noqa: PLC0415
    from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model  # noqa: PLC0415

    device = torch.device("cuda", torch.cuda.current_device())
    gpu = torch.cuda.get_device_name(device)
    if "H200" not in gpu or torch.cuda.mem_get_info(device)[0] < 65 * 1024**3:
        raise RuntimeError(f"The panel expects a free H200, found {gpu}")
    configure_float32_matmul_precision()
    revision = _REVISIONS[_INKLING]
    tokenizer = AutoTokenizer.from_pretrained(_INKLING, revision=revision)
    model = load_frozen_auxiliary_model(
        _INKLING,
        revision=revision,
        dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=False,
        download_tag=None,
        attn_implementation=None,
    ).eval()
    stop = sorted(resolve_eos_token_ids(tokenizer, model.config, model.generation_config))
    if not stop:
        raise RuntimeError("The pinned Inkling checkpoint has no end-of-turn marker")

    def generate(messages, seed, settings=SETTINGS):
        prompt = render_chat_template(
            tokenizer, messages, add_generation_prompt=True, reasoning_effort=settings["reasoning_effort"]
        )
        inputs = tokenize_rendered(tokenizer, prompt, for_generation=True, return_token_type_ids=False)
        batch = inputs.convert_to_tensors("pt", prepend_batch_axis=True).to(device)
        n_input = batch["input_ids"].shape[-1]
        started = time.monotonic()
        with torch.inference_mode(), torch.random.fork_rng(devices=[device]), torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
            ids = model.generate(
                **batch,
                max_new_tokens=settings["max_new_tokens"],
                do_sample=True,
                temperature=settings["temperature"],
                top_p=settings["top_p"],
                top_k=settings["top_k"],
                repetition_penalty=1.0,
                eos_token_id=stop,
                pad_token_id=model.generation_config.pad_token_id,
                return_dict_in_generate=False,
            )[0, n_input:].tolist()
        if not ids:
            raise RuntimeError("The model returned no generation")
        answer = ""
        status = "token_limit"
        if ids[-1] in stop:
            prefix = prompt.rsplit("<|end_message|>", 1)[-1]
            answer = _inkling_text(prefix + tokenizer.decode(ids, clean_up_tokenization_spaces=False))
            status = "public" if answer else "no_public_text"
        return {
            "answer": answer,
            "native_status": status,
            "input_tokens": n_input,
            "generated_tokens": len(ids),
            "rendered_prompt_sha256": digest(prompt.encode()),
            "generation_seconds": round(time.monotonic() - started, 3),
            "gpu": gpu,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        }

    return generate
