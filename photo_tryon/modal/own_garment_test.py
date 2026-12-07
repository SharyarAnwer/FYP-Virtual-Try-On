"""Test: the wearer's own garment, photographed by them (laid flat or on a hanger), put on their photo by FASHN.

Two ways, side by side:
  A. the garment cut out of its background (rembg), cropped and put on white, like a product photo;
  B. the garment photo as taken.
The person's photo gets the deployed photo engine's crop (read-only use of its Framer).

    python -m modal run own_garment_test.py --person <photo> --garment <photo> --out <folder> [--category tops]
"""
import io
from pathlib import Path

import modal

app = modal.App("photo-tryon-own-garment-test")

# fashn_all_views.py's image (FASHN + rembg with its isnet model), copied exactly so Modal reuses it.
fashn_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "onnxruntime-gpu==1.22.0", "pillow")
    .run_commands(
        "git clone --depth 1 https://github.com/fashn-AI/fashn-vton-1.5 /fashn",
        "pip install -e /fashn",
        "python /fashn/scripts/download_weights.py --weights-dir /weights",
    )
    .pip_install("rembg")
    .run_commands("python -c \"from rembg import new_session; new_session('isnet-general-use')\"")
)


def jpeg(picture, quality=92) -> bytes:
    out = io.BytesIO()
    picture.convert("RGB").save(out, "JPEG", quality=quality)
    return out.getvalue()


@app.cls(image=fashn_image, gpu=["L4", "A10G"], timeout=900, scaledown_window=60)
class Own:
    @modal.enter()
    def load(self):
        from fashn_vton import TryOnPipeline
        from rembg import new_session
        self.pipe = TryOnPipeline(weights_dir="/weights", device="cuda")
        self.cutter = new_session("isnet-general-use")

    @modal.method()
    def cut(self, photo: bytes) -> dict:
        """The garment cut out of its background (largest piece only), cropped with a margin, on a white 3:4 page."""
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
        from rembg import remove
        picture = ImageOps.exif_transpose(Image.open(io.BytesIO(photo))).convert("RGB")
        alpha = np.array(remove(picture, session=self.cutter, only_mask=True).convert("L"), np.float32) / 255
        pieces, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8))
        if pieces > 2:
            biggest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            alpha *= cv2.dilate((labels == biggest).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ys, xs = np.where(alpha > 0.5)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        rgb = np.asarray(picture, np.float32)
        on_white = (rgb * alpha[..., None] + 255 * (1 - alpha[..., None])).clip(0, 255).astype(np.uint8)
        garment = Image.fromarray(on_white[y0:y1 + 1, x0:x1 + 1])
        page = Image.new("RGB", (768, 1024), "white")
        garment.thumbnail((700, 950), Image.LANCZOS)
        page.paste(garment, ((768 - garment.width) // 2, (1024 - garment.height) // 2))
        mask_view = Image.fromarray((alpha * 255).astype(np.uint8))
        return {"page": jpeg(page, 95), "mask": jpeg(mask_view, 85)}

    @modal.method()
    def dress(self, person: bytes, garment: bytes, category: str = "tops") -> bytes:
        """The photo engine's FASHN step, with its settings: a flat-lay garment photo."""
        from PIL import Image
        picture = self.pipe(person_image=Image.open(io.BytesIO(person)).convert("RGB"),
                            garment_image=Image.open(io.BytesIO(garment)).convert("RGB"),
                            category=category, garment_photo_type="flat-lay", num_samples=1,
                            num_timesteps=30, guidance_scale=1.5, seed=42, segmentation_free=True).images[0]
        return jpeg(picture.resize((768, 1024), Image.LANCZOS))


@app.local_entrypoint()
def main(person: str, garment: str, out: str, category: str = "tops"):
    from PIL import Image, ImageDraw
    dst = Path(out)
    dst.mkdir(parents=True, exist_ok=True)
    framed = modal.Cls.from_name("photo-tryon-engine", "Framer")().frame.remote(Path(person).read_bytes())
    (dst / "person_framed.jpg").write_bytes(framed)
    own = Own()
    cut = own.cut.remote(Path(garment).read_bytes())
    (dst / "garment_cut.jpg").write_bytes(cut["page"])
    (dst / "garment_mask.jpg").write_bytes(cut["mask"])
    raw = jpeg(Image.open(garment))
    a, b = list(own.dress.starmap([(framed, cut["page"], category), (framed, raw, category)]))
    (dst / "dressed_A_cut_out.jpg").write_bytes(a)
    (dst / "dressed_B_as_taken.jpg").write_bytes(b)

    tiles = [("your photo", framed), ("garment, cut out", cut["page"]), ("A: from the cut-out", a),
             ("B: from the photo as taken", b)]
    sheet = Image.new("RGB", (4 * 480 + 50, 680), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (label, data) in enumerate(tiles):
        pic = Image.open(io.BytesIO(data)).convert("RGB")
        pic.thumbnail((480, 640))
        sheet.paste(pic, (10 + k * 490, 34))
        draw.text((10 + k * 490, 10), label, fill="black")
    sheet.save(dst / "compare.jpg", quality=92)
    print("saved in", dst)
