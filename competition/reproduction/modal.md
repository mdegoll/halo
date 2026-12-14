# Inkling streaming on Modal

The first CPU and RTX comparisons used the [archived worker](../artifacts/inkling-stream/driver.tar.gz). The [pilot receipts](../artifacts/inkling-stream/runs.json) include a startup error before any timing. The [replay](../artifacts/inkling-stream/replay.sh) runs the worker from the recorded revisions in Docker.

The follow-up compared the serial stream with the original Halo base and the mask in one Modal sandbox. This is the relevant excerpt from the launcher. The surrounding code supplied the app, the staged files, the source revisions and a unique job name. The image was `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

~~~python
app=modal.App.lookup(transport.APP,create_if_missing=False)
image=modal.Image.from_registry(transport.IMAGE).entrypoint([])
for f in FILES:image=image.add_local_file(HERE/f,"/study/"+f)
sandbox=modal.Sandbox.create("python","-u","/study/remote.py","rtx","official.py",str(TIMEOUT),app=app,image=image,
         name=job["name"],timeout=TIMEOUT,workdir="/",cpu=(16,16),memory=(16384,32768),runtime="gvisor",
         gpu="RTX-PRO-6000",tags={"study":"inkling-reference","stage":"rtx","commit":REFS["stream"][:12]})
~~~

[Serial run receipt](../artifacts/inkling-reference/run.json) · [Serial result](../artifacts/inkling-reference/report.txt) · [Two-worker comparison on Hugging Face Jobs](../artifacts/packing-workers/official-report.txt)

The submitted result comes from the two-worker comparison. The serial comparison on Modal was an earlier experiment.
