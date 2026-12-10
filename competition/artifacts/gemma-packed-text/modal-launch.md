# Gemma's Modal launcher

This excerpt from the launcher used for the two measured jobs shows how we attached the Gemma code and started the worker. Both jobs requested 16 CPUs. The CPU trial used a VM with a 20-minute limit. The RTX comparison used a gVisor sandbox with one RTX PRO 6000 and a 22-minute limit. [CPU usage](native-cpu/usage.json) · [RTX usage](rtx/usage.json)

The surrounding launcher supplied the stage, input directory, app, job name and measured commit. The excerpt keeps the original calls and arguments, with line breaks for readability.

```python
import modal

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

stage_gpu = stage == "rtx"
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .add_local_file(ROOT / "gemma.bundle", "/input/gemma.bundle")
    .add_local_file(ROOT / "worker.sh", "/input/worker.sh")
)
cap = 1320 if stage_gpu else 1200
options = {
    "cpu": (16, 16),
    "memory": (4096, 32768),
    "runtime": "gvisor" if stage_gpu else "vm",
}
if stage_gpu:
    options["gpu"] = "RTX-PRO-6000"

job = modal.Sandbox.create(
    "bash", "/input/worker.sh", stage,
    app=app,
    image=image,
    name=kind,
    timeout=cap,
    tags={"study": "gemma-packed-text", "stage": stage, "commit": COMMIT[:12]},
    **options,
)
```

The worker ran Halo's reference comparison with three timed repeats per revision after warm-up. The RTX job then measured the base and change individually from fresh checkouts. [Trial protocol](native-protocol.json) · [Reference report](rtx/report.txt)

```bash
python scripts/benchmarks/reference/compare.py run "$row" --base "$base" --repeats 3 --root "$root/reference" || rc=$?
```
