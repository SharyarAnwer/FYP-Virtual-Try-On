"""Test for Live try-on's AI refresh (plan B): Photo try-on's model, FASHN v1.5, with fewer steps on a faster GPU.

Live try-on is to re-dress the wearer every second or two at Photo try-on's quality. Photo try-on dresses with 30
steps on an L4/A10G: about 18 s. This times the same dressing at fewer steps on an H100 (and one on an A10G for the
price), and returns the pictures so the quality can be judged by eye.

Same model, same settings and the same built image as the engine (photo_tryon/modal/engine.py), so nothing new is
downloaded. Run from the repository root:

    modal run photo_tryon/modal/live_refresh_test.py --person <3:4 photo> --garment <garment picture> --out <folder>
"""
import io
import json
import os
import time

import modal

app = modal.App("live-refresh-test")

# The engine's image, step for step, so Modal reuses the one it already built (weights included).
fashn_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "onnxruntime-gpu==1.22.0", "pillow")
    .run_commands(
        "git clone --depth 1 https://github.com/fashn-AI/fashn-vton-1.5 /fashn",
        "pip install -e /fashn",
        "python /fashn/scripts/download_weights.py --weights-dir /weights",
    )
)


@app.cls(image=fashn_image, gpu="H100", timeout=900)
class Refresh:
    @modal.enter()
    def load(self):
        t = time.time()
        from fashn_vton import TryOnPipeline
        self.pipe = TryOnPipeline(weights_dir="/weights", device="cuda")
        self.load_s = time.time() - t

    @modal.method()
    def run(self, person: bytes, garment: bytes, steps: list) -> dict:
        import torch
        from PIL import Image
        p = Image.open(io.BytesIO(person)).convert("RGB")
        g = Image.open(io.BytesIO(garment)).convert("RGB")

        def dress(n):
            return self.pipe(person_image=p, garment_image=g, category="tops", garment_photo_type="flat-lay",
                             num_samples=1, num_timesteps=n, guidance_scale=1.5, seed=42,
                             segmentation_free=True).images[0]

        dress(2)                                         # warm-up: the first call sets up the GPU's kernels
        out = []
        for n in steps:
            torch.cuda.synchronize()
            t = time.time()
            picture = dress(n)
            torch.cuda.synchronize()
            seconds = time.time() - t
            buf = io.BytesIO()
            picture.save(buf, "JPEG", quality=92)
            out.append({"steps": n, "seconds": round(seconds, 2), "jpeg": buf.getvalue()})
        return {"gpu": torch.cuda.get_device_name(0), "load_s": round(self.load_s, 1), "results": out}


@app.local_entrypoint()
def main(person: str, garment: str, out: str):
    os.makedirs(out, exist_ok=True)
    p = open(person, "rb").read()
    g = open(garment, "rb").read()
    report = []
    for gpu, steps in (("H100", [30, 12, 8, 6, 4]), ("A10G", [8])):
        r = Refresh.with_options(gpu=gpu)().run.remote(p, g, steps)
        for item in r["results"]:
            name = f"{gpu}_{item['steps']:02d}steps.jpg"
            with open(os.path.join(out, name), "wb") as f:
                f.write(item["jpeg"])
            report.append({"gpu": r["gpu"], "steps": item["steps"], "seconds": item["seconds"], "file": name})
            print(f"{r['gpu']:<28} {item['steps']:>2} steps  {item['seconds']:>6.2f} s   (model load {r['load_s']} s)")
    with open(os.path.join(out, "timings.json"), "w") as f:
        json.dump(report, f, indent=1)


@app.local_entrypoint()
def frames(persons: str, garment: str, out: str, steps: int = 8):
    """Several live frames (comma-separated 3:4 pictures) dressed at [steps] on the H100, one after another, as Live
    AI would: `modal run photo_tryon/modal/live_refresh_test.py::frames --persons a.jpg,b.jpg --garment g.png --out d`"""
    os.makedirs(out, exist_ok=True)
    g = open(garment, "rb").read()
    refresh = Refresh()
    for path in persons.split(","):
        r = refresh.run.remote(open(path, "rb").read(), g, [steps])
        item = r["results"][0]
        name = os.path.splitext(os.path.basename(path))[0] + f"_dressed_{steps}steps.jpg"
        with open(os.path.join(out, name), "wb") as f:
            f.write(item["jpeg"])
        print(f"{name}: {item['seconds']} s on {r['gpu']}")
