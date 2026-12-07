"""The Photo Try-On engine on Modal: dresses a capture's eight views.

FLUX.2 [dev] (MODEL "flux2", since 2026-12-04) puts on the shirt, the trousers and the shoes in one step, each photo
first cropped to the person. It is told each item in words (the app sends a line per item: sleeve length, collar,
cut), which it needs: without them it kept the wearer's own long sleeves under a short-sleeved shirt. Then only the
parts it dressed (clothes, arms, legs, shoes) are laid on the photo; the face, hair and room stay the photo's own.
It beat FASHN on the wearer's own photo: FASHN drew the right shirt but invented marks on the bare arms. It is slower
(about 60-75 s a view on an H100), so FLUX2_MACHINES H100s dress the eight views between them.

FASHN VTON v1.5 is kept (MODEL "fashn"): all eight views, each photo first cropped to the person. In the side-by-side
test on the same eight photos, FASHN drew the right shirt in the right colour on every view, where Leffa got the
colour wrong on two and never managed the straight back. Live try-on uses FASHN whatever MODEL says.

Leffa is kept: set MODEL to "leffa" to go back to Leffa for seven views and FASHN for the straight back.

FLUX.2's files are in the volume "flux2-weights" (fetched by scratchpad demo_scripts/shoes_flux2.py::fetch).

Once, to put Leffa's trained files into a Modal volume:
    python -m modal run engine.py::fetch_weights
Deploy (once, and again after any change):
    python -m modal deploy engine.py
The address for the app:
    python engine_key.py

The phone talks to it exactly as it talked to the Kaggle engine: PUT the eight photos and the garment
pictures, POST a job, GET its progress and the dressed views.

Live try-on uses the same engine for one photo at a time: POST /live with a frame the phone has already cut to
the person (3:4), then GET dressed.jpg (the frame dressed) and clothes.png (where the new clothes are in it:
128 top, 255 bottom, 0 anything else), which the phone moves with the wearer between dressings.

Live AI (Live try-on's AI mode) asks for a frame dressed and gets the dressed picture straight back: POST /live-ai
with the frame (cut to the person, 3:4) and the garments' ids. It runs on its own H100 at LIVE_AI_STEPS steps, about
1 s a frame (photo_tryon/modal/live_refresh_test.py: 8 steps look almost as 30). One H100 at most, and it shuts down
LIVE_AI_IDLE_S after the last frame, so a forgotten phone cannot run it up for long. POST /live-ai/warm loads the
model when the mode opens, so the first frame does not wait for it.
"""
import io
import json
import os
import re
import secrets
import threading
import time
import traceback

import modal

app = modal.App("photo-tryon-engine")
weights = modal.Volume.from_name("photo-tryon-leffa-weights", create_if_missing=True)
power = modal.Dict.from_name("photo-tryon-photo-power", create_if_missing=True)   # "until": when a wake runs out
AWAKE_HOURS = 2                  # a wake lasts this long at most, so a forgotten one cannot use up the credit
WAKE_ALLOWED = False             # /wake keeps up to 8 GPUs running for AWAKE_HOURS: switched off on the testing
                                 # account (one stray call could use up the credit). True brings it back.
LIVE_KEEP_S = 600                # a live dressing is kept this long for the phone to fetch, then dropped
TOP_LABELS = (4, 7)              # the body-part model's upper clothes and dress
BOTTOM_LABELS = (5, 6, 8)        # skirt, trousers, belt

VIEWS = [f"view_{i}" for i in range(8)]
ORDER = [0, 4, 2, 6, 1, 5, 3, 7]          # front, back, the sides, then the four in between
BACK = {3, 4, 5}                           # these show the back: they get the garments' back pictures
FASHN_VIEW = 4                             # the straight back
GPUS = ["L4", "A10G"]                      # whichever is free first
LIVE_AI_GPU = "H100"                       # Live AI: about 1 s a frame at 8 steps (an A10G takes about 5 s)
LIVE_AI_STEPS = 8
LIVE_AI_IDLE_S = 90                        # the H100 shuts down this long after Live AI's last frame
LIVE_AI_MACHINES = 3                       # Live AI a little behind (key frames): three H100s dress one frame each
# While Live AI a little behind runs, its H100s are held running (Modal otherwise starts the 2nd and 3rd only after
# half a minute or more of queueing); held until this long after its last key frame, then let go (and off after
# LIVE_AI_IDLE_S), so a phone that vanishes mid-run cannot keep them.
LIVE_AI_HOLD_S = 45
CLOTHING_LABELS = (3, 4, 5, 6, 7, 10)      # FASHN's human parser: top, dress, skirt, pants, belt, scarf
# Live AI's mask (an RGB PNG). Blue: what the phone lays over the live camera, the new clothes in the dressed picture
# and any bare torso the AI drew (a deeper neckline). Green: where the old clothes being replaced were in the frame
# sent, which the phone paints out of the live camera wherever the new clothes do not cover them. Red: the person in
# the frame sent. (Laying the AI's arms and legs over too, to hide the old clothes, left loose AI arms beside the
# body once the wearer moved; the AI's wall over the old clothes' place showed as pale patches.)
LIVE_NEW_LABELS = CLOTHING_LABELS + (16,)              # + bare torso
LIVE_OLD_LABELS = {"tops": (3, 4, 10), "bottoms": (4, 5, 6, 7)}
# "flux2": FLUX.2 [dev] for all views, shirt, trousers and shoes in one step. "fashn": FASHN for all views (no shoes).
# "leffa": Leffa, and FASHN for the straight back.
MODEL = "flux2"
FLUX2_MACHINES = 4                         # H100s dressing a capture's views at once (about 60-75 s a view each)
FLUX2_STEPS = 28
FLUX2_KEEP_PHOTO = True                    # only the dressed parts are laid on the photo; face, hair and room are its own
# A top worn out over chosen trousers: FLUX.2 gets one picture of the two, the top laid over the trousers
# (Framer.outfit), not each on its own. False: each on its own, as before 2026-12-05.
FLUX2_OUTFIT = True
OUTFIT_TOP_LENGTH = 0.70                   # the top's height in the outfit picture, of the trousers' length
OUTFIT_OVERLAP = 0.17                      # how far down the trousers the top's hem hangs in its middle, of their length
OUTFIT_EDGE_COVER = 0.09                   # ... and at its least across their waist (a curved hem's sides)
OUTFIT_TOP_WIDTH = 1.15                    # the top's body at least this wide, of the trousers' waist
FLUX2 = "/flux2/FLUX.2-dev"
flux2_weights = modal.Volume.from_name("flux2-weights", create_if_missing=True)
# Kept from the photo when the dressed parts are laid on it, and what counts as dressed (the body-part model's labels).
KEEP_OWN_LABELS = (1, 2, 3, 11)                            # hat, hair, sunglasses, face
DRESSED_LABELS = (4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 17)  # clothes, shoes, legs, arms, scarf

leffa_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "accelerate", "diffusers", "transformers", "einops", "fvcore",
                 "omegaconf", "onnxruntime", "opencv-python-headless", "pycocotools", "av", "config", "cloudpickle",
                 "peft", "safetensors", "scikit-image", "scipy", "timm", "pyyaml", "psutil", "huggingface_hub", "pillow",
                 "matplotlib", "pandas", "imageio", "tqdm", "regex", "torchmetrics")
    .run_commands("git clone --depth 1 https://github.com/franciszzj/Leffa /leffa")
)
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
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]", "pillow")
flux2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "diffusers==0.37.1", "transformers==4.57.6",
                 "accelerate>=1.10,<1.13", "safetensors", "sentencepiece", "protobuf", "pillow", "numpy<2")
)
# Live AI's: FASHN's, and OpenCV for the optical flow between key frames (if FASHN did not bring it already).
live_image = fashn_image.run_commands(
    "python -c 'import cv2' 2>/dev/null || pip install opencv-python-headless==4.10.0.84")


@app.function(image=leffa_image, volumes={"/ckpts": weights}, timeout=3600)
def fetch_weights():
    """Downloads Leffa's trained files into the volume: about 16 GB, once."""
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id="franciszzj/Leffa", local_dir="/ckpts",
                      ignore_patterns=["pose_transfer.pth", "stable-diffusion-xl-1.0-inpainting-0.1/*", "examples/*", "assets/*"])
    weights.commit()
    print(os.listdir("/ckpts"))


@app.cls(image=leffa_image, gpu=GPUS, volumes={"/ckpts": weights}, timeout=600, scaledown_window=120, max_containers=4)
class LeffaDresser:
    STEPS = 12                             # 12 looked as good as 30 in testing
    HEAD = [1, 2, 3, 11]                   # hat, hair (a beard counts as hair), sunglasses, face

    @modal.enter()
    def load(self):
        import sys
        os.chdir("/leffa")
        sys.path.insert(0, "/leffa")
        import threading as _t
        from leffa.model import LeffaModel
        from leffa.inference import LeffaInference
        from leffa_utils.densepose_predictor import DensePosePredictor
        from preprocess.humanparsing.run_parsing import Parsing
        from preprocess.openpose.run_openpose import OpenPose
        ck = "/ckpts"
        self.densepose = DensePosePredictor(config_path=f"{ck}/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
                                            weights_path=f"{ck}/densepose/model_final_162be9.pkl")
        self.parsing = Parsing(atr_path=f"{ck}/humanparsing/parsing_atr.onnx", lip_path=f"{ck}/humanparsing/parsing_lip.onnx")
        self.openpose = OpenPose(body_model_path=f"{ck}/openpose/body_pose_model.pth")
        self.inference = {}
        for name, file in (("viton_hd", "virtual_tryon.pth"), ("dress_code", "virtual_tryon_dc.pth")):
            model = LeffaModel(pretrained_model_name_or_path=f"{ck}/stable-diffusion-inpainting",
                               pretrained_model=f"{ck}/{file}", dtype="float16")
            self.inference[name] = LeffaInference(model=model)
        self.lock = _t.Lock()

    def parse(self, picture):
        import numpy as np
        from PIL import Image
        parse, _ = self.parsing(picture.resize((384, 512)))
        return np.array(parse.resize((384, 512), Image.NEAREST))

    def prepare(self, photo):
        """A phone photo -> the person, upright, filling a 768 x 1024 picture: the same size in every view."""
        import numpy as np
        from PIL import Image, ImageOps
        from leffa_utils.utils import resize_and_center
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        w, h = photo.size
        scale = min(384 / w, 512 / h)
        ox, oy = (384 - w * scale) / 2, (512 - h * scale) / 2
        body = self.parse(resize_and_center(photo, 768, 1024)) != 0
        ys, xs = np.where(body)
        if len(ys) < 500:
            return resize_and_center(photo, 768, 1024).convert("RGB")
        x0, x1 = (xs.min() - ox) / scale, (xs.max() - ox) / scale
        y0, y1 = (ys.min() - oy) / scale, (ys.max() - oy) / scale
        height = (y1 - y0) * 1.12
        width = max(height * 0.75, (x1 - x0) * 1.1)
        height = width / 0.75
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = [int(cx - width / 2), int(cy - height / 2), int(cx + width / 2), int(cy + height / 2)]
        canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
        canvas.paste(photo, (-box[0], -box[1]))
        out = canvas.resize((768, 1024), Image.LANCZOS)
        luma = np.asarray(out.convert("L"), np.float32)[100:920, 230:538].mean()
        if luma < 85:                      # a dim photo is lifted: the model repaints dark photos blotchily
            gamma = np.log(110 / 255) / np.log(max(luma, 10) / 255)
            out = Image.fromarray((255 * (np.asarray(out, np.float32) / 255) ** gamma).clip(0, 255).astype(np.uint8))
        return out

    @staticmethod
    def garment_picture(data: bytes):
        from PIL import Image
        picture = Image.open(io.BytesIO(data)).convert("RGBA")
        canvas = Image.new("RGB", (768, 1024), "white")
        picture.thumbnail((700, 950))
        canvas.paste(picture, ((768 - picture.width) // 2, (1024 - picture.height) // 2), picture)
        return canvas

    def put_on(self, person, garment, kind, model_type, seed=42):
        """Leffa's own steps, with the head kept and only the body repainted (see the Kaggle notebook)."""
        import cv2
        import numpy as np
        from PIL import Image, ImageFilter
        from leffa.transform import LeffaTransform
        from leffa_utils.utils import get_agnostic_mask_hd, get_agnostic_mask_dc
        src = person.convert("RGB")
        src_array = np.array(src)
        model_parse, _ = self.parsing(src.resize((384, 512)))
        keypoints = self.openpose(src.resize((384, 512)))
        if model_type == "viton_hd":
            mask = get_agnostic_mask_hd(model_parse, keypoints, kind)
            densepose = Image.fromarray(self.densepose.predict_seg(src_array)[:, :, ::-1])
        else:
            mask = get_agnostic_mask_dc(model_parse, keypoints, kind)
            seg = self.densepose.predict_iuv(src_array)[:, :, 0:1]
            densepose = Image.fromarray(np.concatenate([seg] * 3, axis=-1))
        parse = np.array(model_parse.resize((384, 512), Image.NEAREST))
        head = cv2.dilate(np.isin(parse, self.HEAD).astype(np.uint8), np.ones((5, 5), np.uint8))
        area = (np.array(mask.resize((384, 512), Image.NEAREST).convert("L")) > 127) & (head == 0)
        mask = Image.fromarray((area * 255).astype(np.uint8)).resize((768, 1024), Image.NEAREST)
        data = LeffaTransform()({"src_image": [src], "ref_image": [garment], "mask": [mask], "densepose": [densepose]})
        out = self.inference[model_type](data, ref_acceleration=False, num_inference_steps=self.STEPS,
                                         guidance_scale=2.5, seed=seed, repaint=False)
        generated = out["generated_image"][0].convert("RGB")
        body = parse != 0
        keep = area & (cv2.dilate(body.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
        rows = np.where(np.isin(parse, self.HEAD).any(axis=1))[0]
        if len(rows):
            keep[:rows.max()] &= body[:rows.max()]
        soft = Image.fromarray((keep * 255).astype(np.uint8)).resize((768, 1024), Image.NEAREST)
        soft = soft.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(3))
        soft = Image.composite(Image.new("L", soft.size, 0), soft, Image.fromarray(head * 255).resize((768, 1024), Image.NEAREST))
        return Image.composite(generated, src, soft)

    @modal.method()
    def frame(self, person: bytes) -> bytes:
        """The photo cropped and scaled as the dressed views are, for the view FASHN dresses."""
        from PIL import Image
        out = io.BytesIO()
        self.prepare(Image.open(io.BytesIO(person))).save(out, "JPEG", quality=95)
        return out.getvalue()

    @modal.method()
    def dress(self, person: bytes, top: bytes | None, bottom: bytes | None) -> bytes:
        from PIL import Image
        picture = self.prepare(Image.open(io.BytesIO(person)))
        if top is not None:
            picture = self.put_on(picture, self.garment_picture(top), "upper_body", "viton_hd")
        if bottom is not None:
            picture = self.put_on(picture, self.garment_picture(bottom), "lower_body", "dress_code")
        out = io.BytesIO()
        picture.save(out, "JPEG", quality=92)
        return out.getvalue()


@app.cls(image=leffa_image, volumes={"/ckpts": weights}, cpu=2.0, memory=4096, timeout=300, scaledown_window=300,
         max_containers=8)
class Framer:
    """Crops a photo to the person, on an ordinary CPU: Leffa's body-part model finds them, nothing else of Leffa runs."""

    @modal.enter()
    def load(self):
        import sys
        os.chdir("/leffa")
        sys.path.insert(0, "/leffa")
        from preprocess.humanparsing.run_parsing import Parsing
        self.parsing = Parsing(atr_path="/ckpts/humanparsing/parsing_atr.onnx", lip_path="/ckpts/humanparsing/parsing_lip.onnx")

    @modal.method()
    def warm(self) -> str:
        return "ok"

    @modal.method()
    def frame(self, person: bytes) -> bytes:
        """The person filling a 768 x 1024 picture, with the margin the dressed views have."""
        import numpy as np
        from PIL import Image, ImageOps
        from leffa_utils.utils import resize_and_center
        photo = ImageOps.exif_transpose(Image.open(io.BytesIO(person))).convert("RGB")
        w, h = photo.size
        scale = min(384 / w, 512 / h)
        ox, oy = (384 - w * scale) / 2, (512 - h * scale) / 2
        parse, _ = self.parsing(resize_and_center(photo, 768, 1024).resize((384, 512)))
        body = np.array(parse.resize((384, 512), Image.NEAREST)) != 0
        ys, xs = np.where(body)
        if len(ys) < 500:
            out_picture = resize_and_center(photo, 768, 1024).convert("RGB")
        else:
            x0, x1 = (xs.min() - ox) / scale, (xs.max() - ox) / scale
            y0, y1 = (ys.min() - oy) / scale, (ys.max() - oy) / scale
            height = (y1 - y0) * 1.12
            width = max(height * 0.75, (x1 - x0) * 1.1)
            height = width / 0.75
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            box = (int(cx - width / 2), int(cy - height / 2), int(cx + width / 2), int(cy + height / 2))
            # Past the photo's edge the nearest row and column of the photo are repeated, not white: a white band
            # showed where feet were near the bottom edge.
            arr = np.asarray(photo)
            ys_i = np.clip(np.arange(box[1], box[3]), 0, h - 1)
            xs_i = np.clip(np.arange(box[0], box[2]), 0, w - 1)
            out_picture = Image.fromarray(arr[ys_i][:, xs_i]).resize((768, 1024), Image.LANCZOS)
        out = io.BytesIO()
        out_picture.save(out, "JPEG", quality=95)
        return out.getvalue()

    @staticmethod
    def product_colours(product: bytes):
        """The product photo's garment as Lab pixels (float, n x 3): all but its white ground, the near-white that
        reaches the picture's edge (white inside the garment, a white shoe's upper, counts as garment). None if
        there is too little of it."""
        import cv2
        import numpy as np
        from PIL import Image
        p = np.asarray(Image.open(io.BytesIO(product)).convert("RGB"))
        white = (p.min(axis=2) >= 235).astype(np.uint8)
        _, parts = cv2.connectedComponents(white)
        edge = set(np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))) - {0}
        cloth = ~np.isin(parts, list(edge))
        if cloth.sum() < 500:
            return None
        return cv2.cvtColor(p, cv2.COLOR_RGB2LAB).astype(np.float32)[cloth]

    @staticmethod
    def palette(lab_p, k: int = 4):
        """A garment's few main colours (k x 3, Lab): a raglan's grey body and teal sleeves are two, not one grey-teal
        average."""
        import cv2
        import numpy as np
        pick = lab_p[np.random.default_rng(0).choice(len(lab_p), min(len(lab_p), 6000), replace=False)]
        _, _, centres = cv2.kmeans(pick, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                                   cv2.KMEANS_PP_CENTERS)
        return centres

    @staticmethod
    def match_colours(B, region, product: bytes, lab_p=None):
        """The garment in [region] of the dressed picture [B] (RGB, float) given the product photo's own colour:
        its hue and how strong the colour is (Lab a, b: mean and spread) set to the product's, and its lightness
        moved halfway to the product's, its contrast (a printed-looking pattern where the product has a faint
        texture) eased towards the product's. Light and shade of the wearer's photo stay. FLUX.2 drifted colours:
        dark brown came out black, a muted grey-green teal a bright blue teal (tests of 2026-12-02 and -04)."""
        import cv2
        import numpy as np
        lab_p = Framer.product_colours(product) if lab_p is None else lab_p
        if lab_p is None or region.sum() < 500:
            return B
        lab = cv2.cvtColor(np.clip(B, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        d = lab[region]
        neutral = np.hypot(lab_p[:, 1] - 128, lab_p[:, 2] - 128).mean() < 6     # a black, white or grey garment
        out = lab.copy()
        if neutral:
            # Any tint the AI gave it taken off, every pixel alike (black jeans came out navy and charcoal,
            # 2026-12-04; this used to leave black, white and grey garments alone), so a brown patch or tan stitching
            # keeps its own colour against the rest.
            for c in (1, 2):
                out[..., c] = lab[..., c] - np.median(d[:, c]) + np.median(lab_p[:, c])
        else:
            for c in (1, 2):
                # Spread only ever eased, never widened: widening tinted a red shoe's white laces blue (2026-12-04).
                s = np.clip(lab_p[:, c].std() / max(d[:, c].std(), 1e-3), 0.5, 1.0)
                out[..., c] = (lab[..., c] - d[:, c].mean()) * s + lab_p[:, c].mean()
        s = 0.5 + 0.5 * np.clip(lab_p[:, 0].std() / max(d[:, 0].std(), 1e-3), 0.4, 1.0)
        out[..., 0] = (lab[..., 0] - d[:, 0].mean()) * s + d[:, 0].mean() + 0.5 * (lab_p[:, 0].mean() - d[:, 0].mean())
        if not neutral:
            # White, grey and black parts of a coloured garment (laces, soles, stitching, a raglan's grey body) keep
            # their own colour: the correction is weighed by how coloured each pixel already is.
            chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
            weight = np.clip((chroma - 6) / 14, 0, 1)[..., None]
            out = lab + (out - lab) * weight
        fixed = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.0)[..., None]
        return fixed * soft + B * (1 - soft)

    @modal.method()
    def keep(self, photo: bytes, dressed: bytes, items: list | None = None) -> bytes:
        """The [photo] with only what was dressed taken from [dressed] (FLUX.2's whole repainted picture): clothes,
        shoes, arms and legs, where they are in either picture, with a soft edge and the dressed picture's tones
        matched to the photo's round them. The face, hair and the rest of the room stay the photo's own pixels.
        [items]: (product picture, "top" | "bottom" | "shoe"): each garment's colour set to its product photo's."""
        import cv2
        import numpy as np
        from PIL import Image
        a = Image.open(io.BytesIO(photo)).convert("RGB")
        b = Image.open(io.BytesIO(dressed)).convert("RGB").resize(a.size, Image.LANCZOS)
        w, h = a.size

        def labels(picture):
            parse, _ = self.parsing(picture.resize((384, 512)))
            return np.array(parse.resize((w, h), Image.NEAREST))

        la, lb = labels(a), labels(b)
        take = (np.isin(la, DRESSED_LABELS) | np.isin(lb, DRESSED_LABELS)).astype(np.uint8)
        if take.sum() < 0.01 * w * h:                    # nobody found: the dressed picture as it is
            return dressed
        k = max(5, h // 60) | 1
        take = cv2.dilate(take, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        take[np.isin(la, KEEP_OWN_LABELS)] = 0
        # What was not chosen stays the wearer's own, pixel for pixel: FLUX.2 tucked an own shirt into new trousers
        # (2026-12-04). Layered as worn: an own top stays whole over new trousers; own trousers stay except where a
        # new top hangs over them; own shoes stay except where new trousers' hems come down over them.
        own = np.zeros((h, w), bool)
        if items is not None:
            dressed_kinds = {kind for _, kind in items}
            if "top" not in dressed_kinds:
                own |= la == 4
            if "bottom" not in dressed_kinds:
                own |= np.isin(la, (5, 6, 8)) & ~np.isin(lb, (4, 7))
            if "shoe" not in dressed_kinds:
                own |= np.isin(la, (9, 10)) & ~np.isin(lb, (5, 6))
            own = cv2.morphologyEx(own.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            if "top" not in dressed_kinds:
                # No top chosen: nothing above the waist changes at all (the own trousers' top, less a little for a
                # higher waistband). A strip beside the own sleeve was taken from FLUX.2 and coloured as trousers
                # (2026-12-04).
                rows = np.isin(la, (5, 6)).sum(axis=1)
                if rows.max() > 0.02 * w:
                    waist = int(np.argmax(rows >= 0.25 * rows.max())) - int(0.03 * h)
                    if waist > 0:
                        take[:waist] = 0
        A, B = np.asarray(a, np.float32), np.asarray(b, np.float32)
        # First FLUX.2's picture as a whole brought to the photo's light, matched on the room round what is taken
        # (background in both pictures; never on clothes kept as the wearer's own, which differ from FLUX.2's by
        # design and darkened new trousers in a check). Then each garment's own colour is set, last, so this does
        # not undo it (it lightened black jeans in a check, 2026-12-05).
        ring = (cv2.dilate(take, np.ones((3 * k, 3 * k), np.uint8)) > 0) & (take == 0) & (la == 0) & (lb == 0)
        if ring.sum() > 500:
            # One contrast change for all three colours, capped (on a plain wall the spreads are mostly noise, and
            # a different one per colour shifted the clothes' hue in a check); each colour's level moved on its own.
            s = float(np.clip(A[ring].std() / max(B[ring].std(), 1e-3), 0.9, 1.1))
            for c in range(3):
                bs, as_ = B[..., c][ring], A[..., c][ring]
                B[..., c] = (B[..., c] - bs.mean()) * s + as_.mean()
        # Each garment's colour set to its product photo's, on that garment's pixels only: its main areas (not a
        # stray strip the body-part model called trousers), and, where two garments are dressed, only the pixels
        # nearer its own colours than the other's (a waistband the model called top went grey, 2026-12-04).
        parts_of = {"top": (4, 7), "bottom": (5, 6), "shoe": (9, 10)}
        colours = {kind: self.product_colours(product) for product, kind in items or [] if product and kind in parts_of}
        colours = {kind: c for kind, c in colours.items() if c is not None}
        palettes = {kind: self.palette(c) for kind, c in colours.items()} if len(colours) > 1 else {}
        lab_b = cv2.cvtColor(np.asarray(b), cv2.COLOR_RGB2LAB).astype(np.float32) if palettes else None

        def nearest(centres):                           # each pixel's distance to the nearest of [centres]
            d = lab_b[..., None, :] - centres[None, None, :, :]
            d[..., 0] *= 0.5                            # lightness counts less than colour: shade is the photo's
            return np.sqrt((d ** 2).sum(-1)).min(-1)

        for kind, lab_p in colours.items():
            region = cv2.erode(np.isin(lb, parts_of[kind]).astype(np.uint8), np.ones((3, 3), np.uint8))
            n, comp, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
            if n > 2:
                areas = stats[1:, cv2.CC_STAT_AREA]
                region = np.isin(comp, 1 + np.where(areas >= 0.1 * areas.max())[0]).astype(np.uint8)
            region = region > 0
            if kind in palettes:
                mine = nearest(palettes[kind])
                for other, centres in palettes.items():
                    if other != kind:
                        region &= mine <= nearest(centres)
            B = self.match_colours(B, region, None, lab_p)
        alpha = cv2.GaussianBlur(take.astype(np.float32), (0, 0), k / 3)[..., None]
        if own.any():                                   # a crisp edge (2 px) round what stays the wearer's own
            alpha = alpha * (1 - cv2.GaussianBlur(own.astype(np.float32), (0, 0), 2.0)[..., None])
        out = np.clip(B * alpha + A * (1 - alpha), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "JPEG", quality=92)
        return buf.getvalue()

    @modal.method()
    def garment(self, picture: bytes, kind: str) -> bytes:
        """The garment alone (a PNG with a see-through background) from whatever picture of it was given: [kind] is
        "top", "bottom" or "shoe". A picture already cut out onto white comes back as it was. A photo of someone
        wearing it: only that garment is kept (the body-part model's labels), not the wearer, their other clothes
        or their shoes - which FLUX.2 would otherwise copy, and the colour fix would measure. A product photo on a
        plain backdrop: the backdrop and its shadow are taken away (the backdrop fitted as a gentle gradient from
        the picture's edges; garment is what differs from it in colour or has the fabric's texture)."""
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(picture))).convert("RGB")
        rgb = np.asarray(im)
        h, w = rgb.shape[:2]
        edge = np.concatenate([rgb[:6].reshape(-1, 3), rgb[-6:].reshape(-1, 3),
                               rgb[:, :6].reshape(-1, 3), rgb[:, -6:].reshape(-1, 3)])
        if (edge.min(axis=1) >= 246).mean() > 0.97:              # already cut out onto white
            return picture

        # Who is in it: the body-part model on the picture fitted into 3:4, its labels mapped back.
        scale = min(384 / w, 512 / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = Image.new("RGB", (384, 512), "white")
        ox, oy = (384 - nw) // 2, (512 - nh) // 2
        canvas.paste(im.resize((nw, nh), Image.LANCZOS), (ox, oy))
        parse, _ = self.parsing(canvas)
        labels = cv2.resize(np.array(parse)[oy:oy + nh, ox:ox + nw].astype(np.uint8), (w, h),
                            interpolation=cv2.INTER_NEAREST)
        parts = {"top": (4, 7), "bottom": (5, 6, 8), "shoe": (9, 10)}.get(kind, (4, 5, 6, 7))
        worn = np.isin(labels, (11, 12, 13, 14, 15)).mean() > 0.003     # a face, arms or legs: someone wears it
        biggest = self.biggest

        if worn:
            m = np.isin(labels, parts).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            m = biggest(m, 2 if kind == "shoe" else 1)
            # The body-part model works small (384 x 512): its edge is rough and takes in bits of the wall. GrabCut
            # settles it on the garment's own edge: the model's garment as likely, its middle as sure, the wearer's
            # skin, other clothes and shoes (away from the edge) as surely not.
            k = max(5, min(h, w) // 60) | 1
            gc = np.full((h, w), cv2.GC_BGD, np.uint8)
            gc[cv2.dilate(m, np.ones((3 * k, 3 * k), np.uint8)) > 0] = cv2.GC_PR_BGD
            gc[m > 0] = cv2.GC_PR_FGD
            gc[cv2.erode(m, np.ones((2 * k, 2 * k), np.uint8)) > 0] = cv2.GC_FGD
            others = (labels > 0) & ~np.isin(labels, parts)
            gc[(cv2.erode(others.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & (gc != cv2.GC_FGD)] = cv2.GC_BGD
            try:
                bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
                cv2.grabCut(np.ascontiguousarray(rgb), gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
                refined = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
                if refined.sum() > 0.5 * m.sum():
                    m = biggest(cv2.morphologyEx(refined, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)),
                                2 if kind == "shoe" else 1)
            except cv2.error:
                pass                                             # the model's own outline, as it was
            m = cv2.erode(m, np.ones((3, 3), np.uint8))
        else:
            m = self.backdrop_mask(rgb, kind)
        if m.sum() < 0.01 * w * h:                               # nothing found: the picture as it was
            return picture
        alpha = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8) * 255).astype(np.uint8)
        ys, xs = np.nonzero(m)
        y0, y1 = max(0, ys.min() - 6), min(h, ys.max() + 7)
        x0, x1 = max(0, xs.min() - 6), min(w, xs.max() + 7)
        out = io.BytesIO()
        Image.fromarray(np.dstack([rgb, alpha])[y0:y1, x0:x1], "RGBA").save(out, "PNG")
        return out.getvalue()

    @staticmethod
    def biggest(mask, n: int = 1):
        """The [n] largest connected parts of [mask] (0/1)."""
        import cv2
        import numpy as np
        count, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count <= 1:
            return mask.astype(np.uint8)
        keep = 1 + np.argsort(st[1:, cv2.CC_STAT_AREA])[::-1][:n]
        return np.isin(lab, keep).astype(np.uint8)

    def backdrop_mask(self, rgb, kind: str):
        """Where the garment is (1) in a product photo on a plain backdrop: the backdrop and its shadow taken away
        (the backdrop fitted as a gentle gradient from the picture's edges; garment is what differs from it in colour
        or has the fabric's texture). Holes are filled, unless backdrop shows through them (between a sleeve and the
        body, between the legs)."""
        import cv2
        import numpy as np
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        border = np.zeros((h, w), bool)
        border[:12], border[-12:], border[:, :12], border[:, -12:] = True, True, True, True
        A = np.stack([xx[border], yy[border], np.ones(border.sum())], 1).astype(np.float64)
        back = np.zeros((h, w, 3), np.float32)
        for c in range(3):
            coef, *_ = np.linalg.lstsq(A, rgb[..., c][border].astype(np.float64), rcond=None)
            back[..., c] = coef[0] * xx + coef[1] * yy + coef[2]
        diff = np.abs(rgb.astype(np.float32) - back).max(axis=2)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        tex = cv2.blur(np.sqrt(np.maximum(cv2.blur(gray * gray, (5, 5)) - cv2.blur(gray, (5, 5)) ** 2, 0)), (7, 7))
        sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
        m = ((diff > 42) | ((sat > 40) & (diff > 18)) | (tex > 2.2)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = self.biggest(m, 2 if kind == "shoe" else 1)
        count, lab, st, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8))
        outside = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        for i in range(1, count):
            if i in outside:
                continue
            hole = lab == i
            if not (diff[hole].mean() < 30 and tex[hole].mean() < 2.0 and st[i, cv2.CC_STAT_AREA] > 300):
                m[hole] = 1
        return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    @modal.method()
    def outfit(self, top: bytes, bottom: bytes) -> bytes:
        """One picture of a top worn out over trousers, as a shop shows an outfit: the trousers, and the top laid over
        them with its hem hanging over their waistband down to the hips (a light shadow under the hem). FLUX.2 copies
        its pictures closely: given the trousers' picture on its own it showed their waistband, button and belt loops
        above a shortened top, whatever the words said (2026-12-05, twice). Sizes: the top OUTFIT_TOP_LENGTH of the
        trousers' length, OUTFIT_OVERLAP of it over them."""
        import cv2
        import numpy as np
        from PIL import Image, ImageOps

        def alone(data: bytes, kind: str):
            """The garment's colours and its outline (0..1), cropped to it. A cut-out (the catalogue's tops are) has
            its own see-through edge, used as it is, less its last few pixels (a light fringe of the old backdrop).
            Else the outline is found on the backdrop (backdrop_mask), which takes in a few pixels of it: on white
            unseen, but a white band where a top lies over trousers (2026-12-05), so light pixels at its edge go."""
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
            alpha = None
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                a = np.asarray(im.getchannel("A"))
                if (a < 128).mean() > 0.02:
                    alpha = a
                white = Image.new("RGB", im.size, "white")
                white.paste(im, (0, 0), im)
                im = white
            rgb = np.ascontiguousarray(np.asarray(im.convert("RGB")))
            k = max(2, round(min(rgb.shape[:2]) / 200))
            if alpha is not None:
                m = cv2.erode((alpha > 127).astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            else:
                m = self.backdrop_mask(rgb, kind)
                ring = m.astype(bool) & ~cv2.erode(m, np.ones((6 * k + 1, 6 * k + 1), np.uint8)).astype(bool)
                light = (rgb.min(axis=2) > 225) & (rgb.max(axis=2).astype(int) - rgb.min(axis=2) < 14)
                m = self.biggest(m & ~(ring & light).astype(np.uint8))
            if m.sum() < 0.01 * m.size:                           # not found: whatever is not white
                m = (rgb.min(axis=2) < 235).astype(np.uint8)
            ys, xs = np.nonzero(m)
            rgb, m = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1], m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            return rgb.astype(np.float32), cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)

        tr, ta = alone(top, "top")
        br, ba = alone(bottom, "bottom")
        hb, wb = ba.shape
        waist = np.nonzero(ba[:max(2, hb // 25)].max(axis=0) > 0.5)[0]
        w0, w1 = (int(waist.min()), int(waist.max())) if len(waist) else (0, wb - 1)

        def body_width(a) -> int:
            """The top's body just above its hem: the run of garment around its middle (not the sleeves)."""
            mid = a.shape[1] // 2
            rows = np.nonzero(a[:, mid] > 0.5)[0]
            if not len(rows):
                return a.shape[1]
            row = a[max(0, rows.max() - max(2, a.shape[0] // 25))] > 0.5
            left, right = mid, mid
            while left > 0 and row[left - 1]:
                left -= 1
            while right < len(row) - 1 and row[right + 1]:
                right += 1
            return right - left + 1

        # Size: the top OUTFIT_TOP_LENGTH of the trousers' length, but its body at least OUTFIT_TOP_WIDTH of their
        # waist, or the waistband's corners show beside the hem (the grey raglan on the rinse jeans, 2026-12-05).
        s = OUTFIT_TOP_LENGTH * hb / ta.shape[0]
        s = min(1.5 * s, max(s, OUTFIT_TOP_WIDTH * (w1 - w0 + 1) / max(1, body_width(ta))))
        size = (max(1, round(ta.shape[1] * s)), max(1, round(ta.shape[0] * s)))
        how = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        tr, ta = np.clip(cv2.resize(tr, size, interpolation=how), 0, 255), np.clip(cv2.resize(ta, size), 0, 1)
        ht, wt = ta.shape
        # The top's middle over the middle of the trousers' waist.
        dx = round((w0 + w1) / 2 - wt / 2)                       # the top's left edge from the trousers' left edge
        # Height: by the hem itself, column by column across the waist - not by the picture's bottom, which on a
        # raglan is its cuffs, hanging lower than the hem (its waistband then showed, 2026-12-05). The hem covers
        # the waist by OUTFIT_OVERLAP in the middle and OUTFIT_EDGE_COVER at its least (a curved hem's sides).
        cols = np.arange(w0, w1 + 1) - dx
        cols = cols[(cols >= 0) & (cols < wt)]
        filled = ta[:, cols] > 0.5
        lowest = (ht - 1 - np.argmax(filled[::-1], axis=0))[filled.any(axis=0)]
        if len(lowest):
            hem_mid, hem_min = int(lowest[len(lowest) // 2]), int(lowest.min())
        else:
            hem_mid = hem_min = ht - 1
        margin = max(12, hb // 30)
        bx = margin + max(0, -dx)
        tx, ty = bx + dx, margin
        by = ty + max(0, min(hem_min - round(OUTFIT_EDGE_COVER * hb), hem_mid - round(OUTFIT_OVERLAP * hb)))
        H = max(ty + ht, by + hb) + margin
        W = max(tx + wt, bx + wb) + margin
        canvas = np.full((H, W, 3), 255.0, np.float32)
        a_b = np.zeros((H, W), np.float32)
        a_b[by:by + hb, bx:bx + wb] = ba
        canvas[by:by + hb, bx:bx + wb] = canvas[by:by + hb, bx:bx + wb] * (1 - ba[..., None]) + br * ba[..., None]
        a_t = np.zeros((H, W), np.float32)
        a_t[ty:ty + ht, tx:tx + wt] = ta
        drop = max(2, hb // 120)
        shadow = cv2.GaussianBlur(np.roll(a_t, drop, axis=0), (0, 0), max(2.0, hb / 150))
        canvas *= (1 - 0.3 * shadow * a_b * (1 - a_t))[..., None]
        canvas[ty:ty + ht, tx:tx + wt] = (canvas[ty:ty + ht, tx:tx + wt] * (1 - ta[..., None]) + tr * ta[..., None])
        out = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
        if max(out.size) > 1600:
            k = 1600 / max(out.size)
            out = out.resize((round(out.width * k), round(out.height * k)), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, "PNG")
        return buf.getvalue()

    @modal.method()
    def clothes(self, dressed: bytes) -> bytes:
        """Where the clothes are in a dressed picture, as a PNG of the same size: 128 top, 255 bottom, 0 elsewhere
        (far apart, so no colour handling on the phone can mistake one for the other)."""
        import numpy as np
        from PIL import Image
        picture = Image.open(io.BytesIO(dressed)).convert("RGB")
        parse, _ = self.parsing(picture.resize((384, 512)))
        labels = np.array(parse.resize(picture.size, Image.NEAREST))
        out = np.zeros(labels.shape, np.uint8)
        out[np.isin(labels, TOP_LABELS)] = 128
        out[np.isin(labels, BOTTOM_LABELS)] = 255
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "PNG")
        return buf.getvalue()


@app.cls(image=flux2_image, volumes={"/flux2": flux2_weights}, gpu="H100", memory=32768, timeout=900,
         scaledown_window=120, max_containers=FLUX2_MACHINES)
class FluxDresser:
    """FLUX.2 [dev]'s image model on an H100 (64.5 GB): dresses a photo from the item pictures and an instruction
    already read (flux2_prompt). Its text reader (48 GB) does not fit beside it: that is PromptReader's."""

    @modal.enter()
    def load(self):
        import torch
        from diffusers import Flux2Pipeline, Flux2Transformer2DModel
        torch.backends.cuda.matmul.allow_tf32 = True
        t0 = time.time()
        transformer = Flux2Transformer2DModel.from_pretrained(FLUX2, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                              device_map="cuda")
        self.pipe = Flux2Pipeline.from_pretrained(FLUX2, transformer=transformer, text_encoder=None, tokenizer=None,
                                                  torch_dtype=torch.bfloat16)
        self.pipe.to("cuda")
        print(f"FLUX.2 loaded in {time.time() - t0:.0f} s")

    @modal.method()
    def warm(self) -> str:
        return "ok"

    @modal.method()
    def dress(self, person: bytes, items: list, instruction: bytes) -> bytes:
        """[person] (cropped to them) dressed in [items] (their pictures, in the instruction's image order)."""
        import torch
        from PIL import Image
        embeds = torch.load(io.BytesIO(instruction)).to("cuda", torch.bfloat16)
        picture = Image.open(io.BytesIO(person)).convert("RGB")
        pictures = [Image.open(io.BytesIO(item)).convert("RGB") for item in items]
        w, h = picture.width // 16 * 16, picture.height // 16 * 16
        t0 = time.time()
        with torch.no_grad():
            out = self.pipe(prompt_embeds=embeds, image=[picture] + pictures, height=h, width=w,
                            num_inference_steps=FLUX2_STEPS, guidance_scale=4.0,
                            generator=torch.Generator("cuda").manual_seed(42)).images[0]
        print(f"dressed in {time.time() - t0:.0f} s")
        out = out.resize(picture.size, Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=92)
        return buf.getvalue()


@app.cls(image=flux2_image, volumes={"/flux2": flux2_weights}, gpu=["H100", "A100-80GB"], memory=32768, timeout=600,
         scaledown_window=60, max_containers=1)
class PromptReader:
    """FLUX.2's text reader (Mistral, 48 GB) alone: reads an instruction into what the image model takes. Each
    instruction is read once ever (flux2_prompt keeps it), so this runs only for an outfit never dressed before."""

    @modal.enter()
    def load(self):
        import torch
        from diffusers import Flux2Pipeline
        from transformers import Mistral3ForConditionalGeneration
        text_encoder = Mistral3ForConditionalGeneration.from_pretrained(FLUX2, subfolder="text_encoder",
                                                                        torch_dtype=torch.bfloat16, device_map="cuda")
        self.reader = Flux2Pipeline.from_pretrained(FLUX2, transformer=None, vae=None, text_encoder=text_encoder,
                                                    torch_dtype=torch.bfloat16)

    @modal.method()
    def read(self, text: str) -> bytes:
        import torch
        try:                                             # only a check, for the logs
            tokens = len(self.reader.tokenizer.tokenizer(text)["input_ids"])
            print(f"instruction: {tokens} tokens" + (" - TOO LONG, its end is cut" if tokens > 470 else ""))
        except Exception as e:
            print(f"could not count the instruction's tokens: {e}")
        with torch.no_grad():
            embeds = self.reader.encode_prompt(prompt=text, device=torch.device("cuda"))[0]
        buf = io.BytesIO()
        torch.save(embeds.detach().to("cpu").contiguous(), buf)
        return buf.getvalue()

    def ask(self, images: list, system: str, text: str, max_new_tokens: int) -> str:
        """The text reader as the vision model it is (Mistral Small 3.2): [images] (PIL) looked at, [text] answered."""
        import torch
        from PIL import Image
        shown = []
        for image in images:
            if image.width * image.height > 768 * 768:        # the pipeline's own cap for pictures it reads
                s = (768 * 768 / (image.width * image.height)) ** 0.5
                image = image.resize((int(image.width * s), int(image.height * s)), Image.LANCZOS)
            shown.append({"type": "image", "image": image})
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": shown + [{"type": "text", "text": text}]}]
        inputs = self.reader.tokenizer.apply_chat_template([messages], add_generation_prompt=True, tokenize=True,
                                                           return_dict=True, return_tensors="pt")
        model = self.reader.text_encoder
        inputs = {k: (v.to("cuda", model.dtype) if k == "pixel_values" else v.to("cuda")) if hasattr(v, "to") else v
                  for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        return self.reader.tokenizer.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                                             skip_special_tokens=True)[0]

    @modal.method()
    def describe_pair(self, front: bytes, back: bytes | None, kind: str) -> str:
        """A garment in words, each side its own description, from its pictures (front, and back if there is one),
        looked at together: the same garment, so the same colour and fabric words on both sides. Answers two lines,
        "FRONT: ..." and "BACK: ...". One line for the whole garment leaked the back's pockets onto the front views,
        and the back of black jeans described alone came out "dark blue, slant pockets, a button" (2026-12-04).
        A dark garment is also shown brightened, so its pockets, stitching and patches can be seen."""
        import numpy as np
        from PIL import Image
        pictures = [Image.open(io.BytesIO(p)).convert("RGB") for p in (front, back) if p]
        a = np.asarray(pictures[0]).astype(np.float32)
        cloth = a.min(axis=2) < 235                           # all but the white ground
        dark = cloth.sum() > 500 and a[cloth].mean() < 70
        if dark:
            pictures += [Image.fromarray((255 * (np.asarray(p) / 255.0) ** 0.45).astype(np.uint8)) for p in pictures]
        two = back is not None
        what = {"top": "a top (a shirt, T-shirt, polo, sweater or similar)", "bottom": "a pair of trousers",
                "shoe": "a pair of shoes"}.get(kind, "a garment")
        detail = {"top": "the sleeve length and exactly where the sleeves end, the collar or neckline, how long the "
                         "body is, and the hem",
                  "bottom": "the leg shape (straight, slim, tapered or wide) and the waistband; do not describe their "
                            "length or hems, they are always worn full length",
                  "shoe": "the type of shoe, the heel, the sole, the laces or fastening"}.get(kind, "the shape")
        if kind == "shoe":
            intro, answer = f"Picture 1 shows {what}.", "Answer in exactly one line:\nFRONT: a ..."
        elif two:
            intro = f"Picture 1 shows the front of {what} and picture 2 shows the back of the same garment."
            answer = ("Answer in exactly two lines:\nFRONT: a ... (the front only)\nBACK: the back of ... (the back "
                      "only)")
        else:
            intro, answer = f"Picture 1 shows the front of {what}.", "Answer in exactly one line:\nFRONT: a ..."
        # The brightened copies are for finding details and telling a small part's hue (brown or grey); how light or
        # dark anything is comes from the real pictures. A brown leather patch on black jeans was called "dark grey"
        # and came out grey (2026-12-05).
        if dark:
            intro += (" Pictures 3 and 4 are the same two pictures brightened so that details are easier to see: use "
                      "them to find the details and to tell the hue of small parts (for example brown or grey), but "
                      "say how light or dark anything is from pictures 1 and 2, which show it as it really is."
                      if len(pictures) == 4 else
                      " Picture 2 is the same picture brightened so that details are easier to see: use it to find the "
                      "details and to tell the hue of small parts (for example brown or grey), but say how light or "
                      "dark anything is from picture 1, which shows it as it really is.")
        text = (intro + " Describe each side for an image editor that must reproduce it exactly, as a noun phrase of "
                "20 to 40 words (not a sentence with \"is\"). Use the same colour and fabric words for every side. Say "
                "the exact colour in plain words (no shop colour names), the fabric and its surface as you see it "
                f"(for example smooth or grainy, and any faded areas), the fit, {detail}, and each detail on that side "
                "such as pockets, belt loops, seams, a patch, a stripe or a printed logo. Give every small part its own "
                "colour, looked at closely: buttons, rivets, zip, a patch and the stitching. Call a button or rivet "
                "metal (silver, brass or copper) only if it clearly shines like metal; otherwise say its colour, for "
                "example black. Do not give a small part the fabric's colour unless it really has it. Mention a "
                "detail only if you can clearly see it in that side's picture: "
                "never guess, and never put one side's details on the other. Describe the garment itself, not how it "
                "lies or is worn in the photo: no creases, wrinkles or folds, and nothing rolled up, cuffed or tucked "
                "in. Do not mention the background, a hanger, a mannequin or a person wearing it, brand names, or "
                "labels and tags inside the garment or hanging from it. " + answer)
        said = self.ask(pictures, "You are a fashion cataloguer. You describe one garment from its photos, exactly "
                        "and plainly, for an image editor that must reproduce it. Reply with the lines asked for only.",
                        text, 260)
        print(f"described {kind}{' (dark, brightened too)' if dark else ''}: {said!r}")
        return said

    @modal.method()
    def tucked(self, photo: bytes) -> str:
        """Whether the person in [photo] wears their top tucked into their trousers: a new top is worn the same way
        (the user's wish, 2026-12-05). Answers "tucked" or "untucked"."""
        from PIL import Image, ImageOps
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(photo))).convert("RGB")
        said = self.ask([image], "You look at photos of people and answer questions about their clothes with one word.",
                        "Look at the person in this photo. Is the top they are wearing (a shirt, T-shirt, sweater or "
                        "similar) tucked into their trousers at the waist, or worn out, hanging over the waistband? "
                        "Answer with one word: tucked or untucked.", 6)
        print(f"top worn: {said!r}")
        return said


@app.function(image=web_image, volumes={"/flux2": flux2_weights}, cpu=0.5, memory=1024, timeout=900)
def flux2_prompt(text: str) -> bytes:
    """[text] read by FLUX.2's text reader (about 16 MB), from the volume if it was read before, else read now (an
    H100 for a minute or two) and kept there."""
    import hashlib
    path = f"/flux2/prompts/{hashlib.sha256(text.encode()).hexdigest()[:40]}.pt"
    flux2_weights.reload()
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    data = PromptReader().read.remote(text)
    os.makedirs("/flux2/prompts", exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    flux2_weights.commit()
    return data


DESCRIBE_VERSION = 4                       # bump when describe_pair's question changes: new words for all
TUCKED_VERSION = 3                         # bump when tucked's question changes (it kept DESCRIBE_VERSION's 3)


def tidy_description(said: str, side: str) -> str | None:
    """The reader's sentence made to follow "Image 2 is ...": one line, no quotes or lead-in, lower-case start, no
    full stop. None if nothing usable came back."""
    import re
    said = (said or "").strip().split("\n")[0].strip().strip("*\"' ")
    said = re.sub(r"^(this|the) (picture|image|photo) shows\s+", "", said, flags=re.I)
    said = re.sub(r"^(this|it) is\s+", "", said, flags=re.I)
    said = re.sub(r"\s+", " ", said).rstrip(" .")
    # "The back of the trousers is a medium green ..." (2026-12-04) -> "the back of the trousers, a medium green ..."
    said = re.sub(r"^((?:the back of )?(?:the|these|this|a pair of) [\w\s-]{1,40}?) (?:is|are) ", r"\1, ", said,
                  count=1, flags=re.I)
    # At most 45 words: FLUX.2 reads 512 tokens (its own system line included) and cuts the rest, and the rules
    # that end the instruction must not be the part cut.
    words = said.split(" ")
    if len(words) > 45:
        said = " ".join(words[:45])
        said = said[:said.rfind(",")] if said.rfind(",") > len(said) // 2 else said
    said = said.rstrip(" .,;")
    if len(said) < 12:
        return None
    said = said[0].lower() + said[1:]
    if side == "back" and not said.startswith("the back"):
        said = "the back of " + said
    return said


def split_sides(said: str) -> dict:
    """The reader's "FRONT: ..." / "BACK: ..." lines as {"front": ..., "back": ...}, each tidied (None if unusable)."""
    import re
    out = {}
    for line in (said or "").splitlines():
        m = re.match(r"^\W*(front|back)\W*:\s*(.+)$", line.strip(), flags=re.I)
        if m and m.group(1).lower() not in out:
            out[m.group(1).lower()] = tidy_description(m.group(2), m.group(1).lower())
    return out


@app.function(image=web_image, volumes={"/flux2": flux2_weights}, cpu=0.5, memory=1024, timeout=900)
def flux2_describe_pair(front: bytes, back: bytes | None, kind: str) -> dict:
    """A garment's front and back in words ({"front": ..., "back": ...}), from the volume if these pictures were
    described before, else described now by PromptReader (both pictures looked at together) and kept."""
    import hashlib
    key = hashlib.sha256(front + b"|" + (back or b"")).hexdigest()[:40]
    path = f"/flux2/describe/{key}_{kind}_v{DESCRIBE_VERSION}.json"
    flux2_weights.reload()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    sides = split_sides(PromptReader().describe_pair.remote(front, back, kind))
    os.makedirs("/flux2/describe", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sides, f)
    flux2_weights.commit()
    return sides


# The reader sometimes calls a black garment grey or charcoal, and faded (outfits 2 and 6's black jeans, the back of
# outfit 1's black shirt, 2026-12-06), and FLUX.2 then draws grey acid-wash: the outfit video engine's colour check
# (colour_checked), measured here with Pillow alone, as the web image has no OpenCV or NumPy.
NEUTRAL_CHROMA = 6.0                       # Lab chroma under which a garment's picture has no colour
BLACK_LIGHTNESS = 22.0                     # L* (0-100) under which such a garment is black, whatever was said
EVEN_DARK = 32.0                           # and with 90 % of it under this L*, it is not faded either
GREYS = re.compile(r"\b(?:(?:very|mid|medium|dark|deep|light|pale)[- ])*(?:grey|gray|charcoal)(?:[- ](?:grey|gray))?\b",
                   re.IGNORECASE)
FADING = re.compile(r",?\s*\b(?:(?:slightly|lightly|heavily|a little)\s+)?(?:faded|washed[- ]out|stone-?washed|"
                    r"acid[- ]washed)\b", re.IGNORECASE)


def picture_colour(picture: bytes) -> dict | None:
    """A garment's own colour, measured on its picture (on white): the median lightness L* (0-100) and chroma of the
    pixels that are not the white background, and the L* that 90 % of them stay under. None if too little is found.
    The same measure as the outfit video engine's, in plain Python on a copy at most 384 pixels across."""
    import math
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(picture)).convert("RGB")
    except Exception:
        return None
    img.thumbnail((384, 384))
    lin = [c / 255 / 12.92 if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in range(256)]

    def f(t):
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116
    lights, chromas, total = [], [], 0
    for r, g, b in img.getdata():
        total += 1
        R, G, B = lin[r], lin[g], lin[b]
        fx = f((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.950456)
        fy = f(0.2126 * R + 0.7152 * G + 0.0722 * B)
        fz = f((0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.088754)
        light, chroma = 116 * fy - 16, math.hypot(500 * (fx - fy), 200 * (fy - fz))
        if light > 93 and chroma < 6:
            continue
        lights.append(light)
        chromas.append(chroma)
    if not total or len(lights) < 0.05 * total:
        return None
    lights.sort()
    chromas.sort()
    n = len(lights)
    return {"lightness": lights[n // 2], "chroma": chromas[n // 2], "light90": lights[min(n - 1, int(0.9 * n))]}


def colour_checked(words: str | None, picture: bytes | None) -> str | None:
    """The reader's words for a garment, its own colour checked on [picture]: a black garment it called grey or
    charcoal (and faded) is called black. Only the garment's own colour (before " with ...") is looked at, never
    its details; a garment with colour in it (navy, olive, brown), or one the words already call black, is left as
    said. (The outfit video engine's, word for word.)"""
    if not words or not picture:
        return words
    m = picture_colour(picture)
    if not m or m["chroma"] >= NEUTRAL_CHROMA or m["lightness"] >= BLACK_LIGHTNESS:
        return words
    head, sep, tail = words.partition(" with ")
    if "black" in head.lower() or not GREYS.search(head):
        return words
    head = GREYS.sub("black", head, count=1)
    if m["light90"] < EVEN_DARK:
        head = FADING.sub("", head)
    head = re.sub(r"\s*,(\s*,)+", ",", head)
    return re.sub(r"\s{2,}", " ", head).strip() + sep + tail


@app.function(image=web_image, volumes={"/flux2": flux2_weights}, cpu=0.5, memory=1024, timeout=900)
def flux2_tucked(photo: bytes) -> bool | None:
    """Whether the person in [photo] wears their top tucked in (True), out (False) or unknown (None); asked once per
    photo and kept (one word, nothing else of the photo)."""
    import hashlib
    path = f"/flux2/tucked/{hashlib.sha256(photo).hexdigest()[:40]}_v{TUCKED_VERSION}.txt"
    flux2_weights.reload()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            said = f.read()
    else:
        said = PromptReader().tucked.remote(photo).strip().lower()
        os.makedirs("/flux2/tucked", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(said)
        flux2_weights.commit()
    return False if "untucked" in said else True if "tucked" in said else None


def trousers_named(said: str | None) -> str | None:
    """The trousers' words up to their details ("a pair of straight, mid-blue ... denim trousers"): their colour,
    fabric and fit, without the waistband, button, belt loops and pockets that follow "with". For the outfit
    picture, where the top covers the waistband: the picture shows what can be seen, and naming the waistband's
    parts may make FLUX.2 draw them."""
    if not said:
        return said
    head = said.split(" with ", 1)[0].rstrip(" ,;")
    # Said without "with" (the rinse jeans: "a dark blue, smooth, straight, elasticated waistband, five metal
    # rivets, ... a metal zip and a metal button", 2026-12-05): their parts are dropped one by one.
    parts = ("waist", "belt", "loop", "button", "rivet", "zip", "fly", "pocket", "patch", "label", "stitch", "thread",
             "seam", "logo", "tag")
    kept = [p for p in head.split(", ") if not any(w in p.lower() for w in parts)]
    head = ", ".join(kept).rstrip(" ,;")
    return head if len(head.split()) >= 2 else "a pair of trousers"


def flux2_instruction(words: dict, top: bool, bottom: bool, shoe: bool, tucked: bool | None = None,
                      back: bool = False, outfit: bool = False) -> str:
    """What FLUX.2 is told: image 1 is the person, then each chosen item's picture in turn, each also in words (the
    app's catalogue line, or the engine's own description of that picture - per side: the back views get the back's).
    Plain about what must go (generic: the engine does not know what the wearer has on now), and the rules every
    outfit needs, whatever the garment: found on the user's own tests of 2026-12-04. [outfit]: the top and the
    trousers are one picture, image 2, the top worn out over the trousers (Framer.outfit)."""
    names, lines, n = [], [], 2
    items = ((top, "top", "the top"), (bottom, "bottom", "the trousers"), (shoe, "shoe", "the shoes"))
    if outfit:
        t = (words or {}).get("top")
        b = trousers_named((words or {}).get("bottom"))
        t, b = (w[len("the back of "):] if w and w.startswith("the back of ") else w for w in (t, b))
        names.append("the outfit from image 2")
        lines.append(f"Image 2 shows the outfit {'from the back ' if back else ''}as it is worn, the top over the "
                     "trousers." + (f" In it, the top is {t}, and the trousers are {b}." if t and b else ""))
        n, items = 3, ((shoe, "shoe", "the shoes"),)
    for chosen, key, what in items:
        if not chosen:
            continue
        names.append(f"{what} from image {n}")
        said = (words or {}).get(key)
        lines.append(f"Image {n} is {said}." if said else f"Image {n} shows {what}.")
        n += 1
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    text = f"Dress the person in image 1 in {listed}, exactly as they are. " + " ".join(lines)
    if outfit:
        # Two sets of words for "worn out" were ignored (2026-12-05); the picture shows it, the words only point there.
        text += " The top hangs loose over the trousers, exactly as in image 2."
    elif top:
        # A new top is worn as the person wears their own in image 1 (the user's rule, 2026-12-05). "Worn untucked:
        # its hem hangs loose over the waistband", said near the end, was ignored: the waffle top still ended at the
        # jeans' waistband, front and back (job 2be70360f65b). So the look itself is said, right after the clothes'
        # own words, and what must not show is named. Not known: out, right for every casual top.
        if tucked:
            text += (" The top is tucked in: its hem goes inside the trousers all the way round the waist, as the "
                     "person's own top is in image 1, so the trousers' waistband shows below it.")
        else:
            parts = "and its belt loops" if back else "with its button and belt loops"
            text += (f" The top is worn out over the trousers: its hem hangs down past the waist to the hips"
                     + (", as long as the person's own top in image 1" if tucked is False else "")
                     + f", and covers the trousers' whole waistband {parts}. No part of the waistband is visible.")
    if bottom:
        # Without this the trousers came out cropped above the ankle, and rolled up in another view; "not rolled up"
        # alone still gave rolled hems, so the hem is said as it must look (2026-12-04).
        text += (" The trousers are full length: both legs fall straight down over the ankles to the "
                 + ("shoes" if shoe else "feet") + " and end in plain flat hems, with no fold, no turn-up and no "
                 "rolled or cuffed hem, not cropped above the ankle.")
    if shoe:
        text += " The person wears these shoes on both feet, as a matching left and right pair at a natural size."
    gone = [w for chosen, w in ((top, "top"), (bottom, "trousers")) if chosen]
    if gone:
        many = len(gone) > 1 or gone == ["trousers"]           # "trousers" are plural on their own too
        text += (f" The person's own {' and '.join(gone)} {'are' if many else 'is'} completely replaced: nothing of "
                 f"{'them' if many else 'it'} remains" + (", no long sleeves, no cuffs, no other collar" if top else "") + ".")
    # FLUX.2 added pockets with tabs and a big tag that were in no picture of the front (2026-12-04).
    text += " Nothing is added that is not in the pictures: no extra pockets, tabs, labels, tags or logos."
    if not top:
        # It tucked the wearer's own untucked shirt into the new trousers (2026-12-04).
        text += (" Their own top stays exactly as it is in image 1 and is worn the same way, at the same length: it "
                 "is not tucked into the trousers unless it already was.")
    if not bottom:
        text += " Their own trousers stay as they are, at their full length, not shortened or rolled up."
    if not shoe:
        text += " Their feet and what they wear on them stay as they are."
    text += (" Keep everything else in image 1 exactly the same: the person's face, hair, hands, body shape and pose, "
             "the background, floor, lighting and framing.")
    # FLUX.2 reads 512 tokens, its own system line included, and cuts the rest: the rules that end the instruction
    # must not be the part cut. Top, trousers and shoes at 45 words each came to 337 words (2026-12-05), so past
    # MAX_INSTRUCTION_WORDS the clothes' words are shortened, the longest first, a clause at a time.
    if len(text.split()) > MAX_INSTRUCTION_WORDS:
        said = {k: v for k, v in (words or {}).items() if v and {"top": top, "bottom": bottom, "shoe": shoe}.get(k)}
        longest = max(said, key=lambda k: len(said[k].split()), default=None)
        if longest and len(said[longest].split()) > 25:
            s = said[longest]
            cut = s.rfind(",")
            said[longest] = (s[:cut] if cut > len(s) // 2 else s.rsplit(" ", 1)[0]).rstrip(" ,;")
            return flux2_instruction(said, top, bottom, shoe, tucked, back, outfit)
    return text


MAX_INSTRUCTION_WORDS = 320                # about 430 tokens: under 512 with FLUX.2's own system line


@app.cls(image=fashn_image, gpu=GPUS, timeout=600, scaledown_window=120, max_containers=8)
class FashnDresser:
    @modal.enter()
    def load(self):
        from fashn_vton import TryOnPipeline
        self.pipe = TryOnPipeline(weights_dir="/weights", device="cuda")

    @modal.method()
    def warm(self) -> str:
        return "ok"

    @modal.method()
    def dress(self, person: bytes, top: bytes | None, bottom: bytes | None) -> bytes:
        from PIL import Image
        picture = Image.open(io.BytesIO(person)).convert("RGB")
        # The shirt, then the trousers: the order that gave a clean straight back in the FASHN test.
        # Both maskless: only what FASHN sees as the garment is redrawn, so arms, hands and legs stay the wearer's own.
        # Masked trousers were tried (2026-11-26): they cleared a long old shirt's tail at the hip, but redrew the
        # legs wrongly in side views (thinner, merged). The answer to a long old shirt is the photo: the app asks
        # for a fitted, short-sleeved top that is not long.
        for garment, category in ((top, "tops"), (bottom, "bottoms")):
            if garment is None:
                continue
            picture = self.pipe(person_image=picture, garment_image=Image.open(io.BytesIO(garment)).convert("RGB"),
                                category=category, garment_photo_type="flat-lay", num_samples=1,
                                num_timesteps=30, guidance_scale=1.5, seed=42, segmentation_free=True).images[0]
        picture = picture.resize((768, 1024), Image.LANCZOS)          # the same size as Leffa's views
        out = io.BytesIO()
        picture.save(out, "JPEG", quality=92)
        return out.getvalue()


@app.cls(image=live_image, gpu=LIVE_AI_GPU, cpu=4.0, timeout=600, scaledown_window=LIVE_AI_IDLE_S,
         max_containers=LIVE_AI_MACHINES)
class LiveDresser:
    """Live AI: FASHN on an H100 at LIVE_AI_STEPS steps, one frame at a time per machine. Settings as FashnDresser's
    otherwise. Up to LIVE_AI_MACHINES machines: Live AI a little behind (key) sends a frame every half second."""

    @modal.enter()
    def load(self):
        from fashn_vton import TryOnPipeline
        self.pipe = TryOnPipeline(weights_dir="/weights", device="cuda")

    @modal.method()
    def warm(self) -> str:
        """Readies this machine: one practice dressing, parse and optical flow on a blank picture, so no real frame
        pays for the first run's set-up (seconds); held a moment, so several warm-ups start several machines."""
        t0 = time.time()
        if not getattr(self, "practised", False):
            import cv2
            import numpy as np
            from PIL import Image
            blank = Image.new("RGB", (384, 512), (200, 200, 200))
            buf = io.BytesIO()
            Image.new("RGB", (384, 512), (255, 255, 255)).save(buf, "PNG")
            self._parse(self._dress(blank, buf.getvalue(), None))
            g = np.zeros((64, 48), np.uint8)
            cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g, g, None)
            self.practised = True
        time.sleep(max(0.0, 2 - (time.time() - t0)))
        return "ok"

    def _dress(self, source, top: bytes | None, bottom: bytes | None):
        from PIL import Image
        picture = source
        for garment, category in ((top, "tops"), (bottom, "bottoms")):
            if garment is None:
                continue
            picture = self.pipe(person_image=picture, garment_image=Image.open(io.BytesIO(garment)).convert("RGB"),
                                category=category, garment_photo_type="flat-lay", num_samples=1,
                                num_timesteps=LIVE_AI_STEPS, guidance_scale=1.5, seed=42, segmentation_free=True).images[0]
        if picture.size != source.size:
            picture = picture.resize(source.size, Image.LANCZOS)
        return picture

    def _parse(self, image):
        """FASHN's human parser at half size (quicker; an outline needs no more)."""
        import numpy as np
        from PIL import Image
        small = image.resize((max(1, image.size[0] // 2), max(1, image.size[1] // 2)), Image.BILINEAR)
        return np.asarray(self.pipe.hp_model.predict(np.array(small))).astype(np.uint8)

    @modal.method()
    def key(self, person: bytes, top: bytes | None, bottom: bytes | None, grays: bytes, n: int, gw: int, gh: int,
            cols: int, rows: int) -> tuple:
        """Live AI a little behind: one key frame dressed, and how the camera's picture moved between key frames.

        Back: the dressed picture with its colours matched to the frame sent (by the wall round the person: FASHN
        shifts them a little), JPEG; where the person is in it, a soft-edged alpha PNG (the person in the frame sent,
        old clothes and all, and the new clothes: the AI's picture replaces the person whole); and, for the frames
        between the last key frame and this one ([grays]: n small grey pictures, gw x gh, stacked, the first the
        last key frame and the last this one), the optical flow from each key frame to each of them, sampled on a
        cols x rows grid: where each grid point of the key frame is in that frame, gray px x 16, int16 x then y,
        frame by frame, first the grid from the last key frame then from this one."""
        import cv2
        import numpy as np
        from PIL import Image
        source = Image.open(io.BytesIO(person)).convert("RGB")
        picture = self._dress(source, top, bottom)
        now, was = self._parse(picture), self._parse(source)
        person_on = np.isin(now, LIVE_NEW_LABELS) | (was > 0)
        w, h = picture.size
        on = cv2.resize(np.where(person_on, 255, 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR) > 127
        k = max(3, round(h / 58)) | 1
        grown = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        alpha = cv2.GaussianBlur(grown.astype(np.float32) * 255, (0, 0), k / 6)
        pic = np.asarray(picture).astype(np.float32)
        src = np.asarray(source).astype(np.float32)
        far = 2 * k + 1
        away = cv2.erode((1 - grown).astype(np.uint8), np.ones((far, far), np.uint8)) > 0
        if away.sum() > 500:
            idx = np.flatnonzero(away.ravel())[::max(1, int(away.sum()) // 20000)]
            for c in range(3):
                x, y = pic[..., c].ravel()[idx], src[..., c].ravel()[idx]
                a, b = np.polyfit(x, y, 1)
                if 0.8 < a < 1.25:
                    pic[..., c] = pic[..., c] * a + b
        out = io.BytesIO()
        Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).save(out, "JPEG", quality=90)
        alpha_out = io.BytesIO()
        Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8)).save(alpha_out, "PNG")
        meshes = b""
        if n >= 3 and grays:
            strip = cv2.imdecode(np.frombuffer(grays, np.uint8), cv2.IMREAD_GRAYSCALE)
            if strip is not None and strip.shape == (gh * n, gw):
                frames = [strip[j * gh:(j + 1) * gh] for j in range(n)]
                gx, gy = np.meshgrid(np.linspace(0, gw, cols + 1, dtype=np.float32),
                                     np.linspace(0, gh, rows + 1, dtype=np.float32))
                sx, sy = np.clip(gx, 0, gw - 1), np.clip(gy, 0, gh - 1)
                def grid(pair):
                    j, s = pair
                    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(frames[s], frames[j], None)
                    fx = cv2.remap(flow[..., 0], sx, sy, cv2.INTER_LINEAR)          # forward: s(x) ~ j(x + flow)
                    fy = cv2.remap(flow[..., 1], sx, sy, cv2.INTER_LINEAR)
                    xy = np.stack([gx + fx, gy + fy], -1) * 16
                    return np.clip(np.round(xy), -32768, 32767).astype("<i2").tobytes()
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(4) as pool:
                    meshes = b"".join(pool.map(grid, [(j, s) for j in range(1, n - 1) for s in (0, n - 1)]))
        return out.getvalue(), alpha_out.getvalue(), meshes

    @modal.method()
    def dress(self, person: bytes, top: bytes | None, bottom: bytes | None) -> tuple:
        """The frame dressed, as JPEG, at the frame's own size and shape (FASHN pads and unpads it), and which of its
        pixels the phone is to lay over the live camera, as a PNG of the same size (255, else 0): the clothes in the
        dressed picture AND where the clothes were in the frame sent (FASHN's own human parser, on this GPU: top,
        dress, scarf, skirt, pants, belt). The mask is RGB: see LIVE_NEW_LABELS."""
        import numpy as np
        from PIL import Image
        source = Image.open(io.BytesIO(person)).convert("RGB")
        picture = source
        for garment, category in ((top, "tops"), (bottom, "bottoms")):
            if garment is None:
                continue
            picture = self.pipe(person_image=picture, garment_image=Image.open(io.BytesIO(garment)).convert("RGB"),
                                category=category, garment_photo_type="flat-lay", num_samples=1,
                                num_timesteps=LIVE_AI_STEPS, guidance_scale=1.5, seed=42, segmentation_free=True).images[0]
        if picture.size != source.size:
            picture = picture.resize(source.size, Image.LANCZOS)
        # The parses at half size (quicker; an outline needs no more), the outlines back at the picture's size.
        def parse(image):
            small = image.resize((max(1, image.size[0] // 2), max(1, image.size[1] // 2)), Image.BILINEAR)
            return np.asarray(self.pipe.hp_model.predict(np.array(small))).astype(np.uint8)

        def outline(on):
            big = Image.fromarray(np.where(on, 255, 0).astype(np.uint8)).resize(picture.size, Image.BILINEAR)
            return np.where(np.array(big) > 127, 255, 0).astype(np.uint8)
        old_labels = sorted(set((LIVE_OLD_LABELS["tops"] if top is not None else ()) +
                                (LIVE_OLD_LABELS["bottoms"] if bottom is not None else ())))
        now, was = parse(picture), parse(source)
        mask = np.dstack([outline(was > 0), outline(np.isin(was, old_labels)), outline(np.isin(now, LIVE_NEW_LABELS))])
        out = io.BytesIO()
        picture.save(out, "JPEG", quality=88)
        mask_out = io.BytesIO()
        Image.fromarray(mask).save(mask_out, "PNG")
        return out.getvalue(), mask_out.getvalue()


def on_white(data: bytes) -> bytes:
    """A garment picture with a see-through background, put on white: both models expect a product photo."""
    from PIL import Image
    picture = Image.open(io.BytesIO(data))
    if picture.mode in ("RGBA", "LA", "P"):
        picture = picture.convert("RGBA")
        canvas = Image.new("RGB", picture.size, "white")
        canvas.paste(picture, (0, 0), picture)
        picture = canvas
    out = io.BytesIO()
    picture.convert("RGB").save(out, "PNG")
    return out.getvalue()


def hold_live(machines: int) -> None:
    """[machines] Live AI H100s kept running (0: let go, off after LIVE_AI_IDLE_S)."""
    LiveDresser().update_autoscaler(min_containers=machines)


@app.function(image=web_image, cpu=0.125, memory=256, timeout=3 * 3600)
def live_release() -> None:
    """Lets Live AI's H100s go LIVE_AI_HOLD_S after its last key frame (or when stopped): the one watcher."""
    while True:
        until = power.get("live_until") or 0.0
        if time.time() >= until:
            break
        time.sleep(min(15.0, until - time.time() + 0.5))
    hold_live(0)
    power["live_watch"] = 0.0
    print("Live AI's H100s let go")


def set_awake(machines: int) -> None:
    """[machines] dressing GPUs (and as many croppers) kept running; 0 lets them shut down after their idle time.
    Deploying the engine again also puts it to sleep (Modal goes back to the settings in the code)."""
    FashnDresser().update_autoscaler(min_containers=machines)
    Framer().update_autoscaler(min_containers=machines)


@app.function(image=web_image, cpu=0.125, memory=256, timeout=(AWAKE_HOURS + 1) * 3600)
def auto_sleep(until: float) -> None:
    """Waits out a wake, then lets the GPUs sleep, unless a newer wake (or a sleep) has changed the time since."""
    time.sleep(max(0.0, until - time.time()))
    if power.get("until") == until:
        set_awake(0)
        power["until"] = None
        power["machines"] = 0
        print(f"{AWAKE_HOURS} hours up: the GPUs may sleep again")


@app.function(image=web_image, secrets=[modal.Secret.from_name("photo-tryon-key")],
              max_containers=1, scaledown_window=1200, timeout=1800)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    key = os.environ["TRYON_KEY"]
    api = FastAPI()
    sessions, garments, jobs = {}, {}, {}
    flux2_read = {}                                  # FLUX.2 instructions already read, by their text
    cut_out = {}                                     # garment pictures already cut out, by their content and kind

    pre_cut = set()                                  # (garment, face) the app sent already cut out (PUT ?cut=1)
    originals = {}                                   # garment pictures as the app sent them: a cut-out keeps its
                                                     # see-through edge (garments has them on white)

    def garment_alone(data: bytes | None, kind: str) -> bytes | None:
        """[data] cut down to the garment alone (Framer.garment), on white; once per picture. The safety net for a
        picture that came raw (a product photo on its backdrop, someone wearing it); the catalogue's pictures are cut
        out when they are added to the app and are marked so, and skip this."""
        if not data:
            return data
        import hashlib
        key = (hashlib.sha1(data).hexdigest(), kind)
        if key not in cut_out:
            cut_out[key] = on_white(Framer().garment.remote(data, kind))
        return cut_out[key]

    described = {}                                   # garments already in words, by their pictures and kind
    worn = {}                                        # whether the wearer's top is tucked in, by their front photo

    def describe(g: dict, kind: str, job: dict) -> dict:
        """A garment's sides in the engine's own words, {"front": ..., "back": ...} (flux2_describe_pair: its front
        and back pictures looked at together, once ever). If that fails the job still runs, with the item named only
        ("Image 2 shows the trousers"), as before descriptions."""
        import hashlib
        front, back = g.get("front"), g.get("back")
        if not front:
            return {}
        key = (hashlib.sha1(front).hexdigest(), hashlib.sha1(back).hexdigest() if back else "", kind)
        if key not in described:
            job["stage"] = "reading the clothes"
            try:
                described[key] = flux2_describe_pair.remote(front, back, kind)
            except Exception:
                print(f"describing {kind} failed:\n{traceback.format_exc()[-900:]}")
                return {}
        return described[key]

    def tucked_in(person: dict, job: dict) -> bool | None:
        """Whether the wearer has their top tucked in, from their front photo (flux2_tucked, once per photo); None
        if it could not be told."""
        import hashlib
        photo = person.get("view_0") or next(iter(person.values()))
        key = hashlib.sha1(photo).hexdigest()
        if key not in worn:
            job["stage"] = "looking at how you wear your top"
            try:
                worn[key] = flux2_tucked.remote(photo)
            except Exception:
                print(f"telling tucked or not failed:\n{traceback.format_exc()[-900:]}")
                return None
        return worn[key]
    lock = threading.Lock()

    def error(code, message):
        return JSONResponse({"error": message}, status_code=code)

    def run_job(job):
        try:
            person = sessions[job["session"]]
            top = garments.get(job["top"]) if job["top"] else None
            bottom = garments.get(job["bottom"]) if job["bottom"] else None
            shoe = garments.get(job.get("shoe")) if job.get("shoe") else None
            instruction = None
            if MODEL == "flux2":
                # Each garment picture cut down to the garment alone (a photo of someone wearing it, or a product
                # photo on a backdrop, works as well as a cut-out), once, before the views share them.
                job["stage"] = "preparing the clothes"
                top, bottom, shoe = ({face: pic if (gid, face) in pre_cut else garment_alone(pic, kind)
                                      for face, pic in g.items()} if g else g
                                     for g, gid, kind in ((top, job["top"], "top"), (bottom, job["bottom"], "bottom"),
                                                          (shoe, job.get("shoe"), "shoe")))
                # Each item in words, per side: the app's catalogue line (if it gave one) for the front and the sides,
                # else the engine's own description of the front picture; the back views always get the back
                # picture's own description, so one side's details never land on the other.
                given = job.get("words") or {}
                said = {"front": {}, "back": {}}
                has_back = any(VIEWS[i] in person for i in BACK)
                for g, key in ((top, "top"), (bottom, "bottom"), (shoe, "shoe")):
                    if g is None:
                        continue
                    sides = describe(g, key, job) if not given.get(key) or g.get("back") else {}
                    # A black item the reader called grey (and faded) is called black, as its picture shows (the
                    # outfit video engine's check): grey acid-wash black jeans, 2026-12-06.
                    checked = {side: colour_checked(text, g.get(side) or g.get("front"))
                               for side, text in sides.items()}
                    for side in checked:
                        if checked[side] != sides[side]:
                            print(f"the {key}'s colour ({side}) corrected from its picture: {checked[side][:90]}")
                    sides = checked
                    front = given.get(key) or sides.get("front")
                    said["front"][key] = front
                    said["back"][key] = (sides.get("back") if g.get("back") else None) or front
                # A new top is worn as the wearer wears their own: tucked in or out.
                tucked = tucked_in(person, job) if top is not None else None
                # Worn out over chosen trousers: one picture of the two, the top laid over them (Framer.outfit), per
                # side. If it cannot be made, each on its own as before.
                outfit = {}
                if FLUX2_OUTFIT and top is not None and bottom is not None and not tucked:
                    job["stage"] = "laying out the outfit"
                    for side in ("front", "back") if has_back else ("front",):
                        tf = side if side in top else "front"
                        cut = originals.get(job["top"], {}).get(tf) if (job["top"], tf) in pre_cut else None
                        try:
                            outfit[side] = Framer().outfit.remote(cut or top[tf], bottom.get(side) or bottom["front"])
                        except Exception:
                            print(f"the outfit picture failed:\n{traceback.format_exc()[-900:]}")
                            outfit = {}
                            break
                    for side, picture in outfit.items():
                        job["files"][f"outfit_{side}"] = picture       # what FLUX.2 was shown (to check it)
                # Read once per side for the whole job (and kept: an outfit dressed before is not read again).
                instruction = {}
                for side in ("front", "back") if has_back else ("front",):
                    text = flux2_instruction(said[side], top is not None, bottom is not None, shoe is not None,
                                             tucked, back=side == "back", outfit=side in outfit)
                    if text not in flux2_read:
                        job["stage"] = "reading the outfit"
                        flux2_read[text] = flux2_prompt.remote(text)
                    instruction[side] = flux2_read[text]
                    job.setdefault("instructions", {})[side] = text
                job["stage"] = "dressing your views"

            def one(index):
                view = VIEWS[index]
                face = "back" if index in BACK else "front"
                try:
                    photo = person[view]
                    if MODEL == "flux2":
                        photo = Framer().frame.remote(photo)
                        kinds = [(g.get(face) or g.get("front"), kind)
                                 for g, kind in ((top, "top"), (bottom, "bottom"), (shoe, "shoe")) if g is not None]
                        items = [item for item, _ in kinds]
                        if face in outfit:                       # the top and trousers as one picture, then shoes
                            items = [outfit[face]] + items[2:]
                        picture = FluxDresser().dress.remote(photo, items, instruction[face])
                        with lock:                              # FLUX.2's own picture, before keep (to check it)
                            job["files"][view + "_raw"] = picture
                        if FLUX2_KEEP_PHOTO:
                            # Colour from the front picture in every view: a back photo taken in shade made the
                            # back view darker than the front (2026-12-04).
                            colour = [(g.get("front") or g.get(face), kind) for g, kind in
                                      ((top, "top"), (bottom, "bottom"), (shoe, "shoe")) if g is not None]
                            picture = Framer().keep.remote(photo, picture, colour)
                        with lock:
                            job["files"][view] = picture
                            job["files"][view + "_before"] = photo
                            job["parts"].append(view)
                            job["seconds"][view] = round(time.time() - job["t0"], 1)
                            job["stage"] = f"{len(job['parts'])} of {len(person)} views ready"
                        return
                    by_fashn = MODEL == "fashn" or index == FASHN_VIEW
                    if by_fashn:
                        photo = Framer().frame.remote(photo)
                    dresser = FashnDresser() if by_fashn else LeffaDresser()
                    picture = dresser.dress.remote(photo,
                                                   (top.get(face) or top.get("front")) if top else None,
                                                   (bottom.get(face) or bottom.get("front")) if bottom else None)
                    with lock:
                        job["files"][view] = picture
                        # The photo as framed for dressing: the app's before/after slider lines up with it exactly.
                        job["files"][view + "_before"] = photo
                        job["parts"].append(view)
                        job["seconds"][view] = round(time.time() - job["t0"], 1)
                        job["stage"] = f"{len(job['parts'])} of {len(person)} views ready"
                except Exception:
                    with lock:
                        job["error"] = traceback.format_exc()[-900:]

            threads = [threading.Thread(target=one, args=(i,)) for i in ORDER if VIEWS[i] in person]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        except Exception:
            job["error"] = traceback.format_exc()[-900:]
        job["state"] = "error" if job["error"] else "done"
        job["stage"] = job["state"]
        job["seconds"]["total"] = round(time.time() - job["t0"], 1)

    def run_live(job, photo):
        """Live try-on: one frame dressed, then where its new clothes are."""
        try:
            top = garments.get(job["top"]) if job["top"] else None
            bottom = garments.get(job["bottom"]) if job["bottom"] else None
            face = job["face"]
            dressed = FashnDresser().dress.remote(photo,
                                                  (top.get(face) or top.get("front")) if top else None,
                                                  (bottom.get(face) or bottom.get("front")) if bottom else None)
            with lock:
                job["files"]["dressed"] = dressed
                job["parts"].append("dressed")
                job["seconds"]["dressed"] = round(time.time() - job["t0"], 1)
                job["stage"] = "finding the clothes"
            mask = Framer().clothes.remote(dressed)
            with lock:
                job["files"]["clothes"] = mask
                job["parts"].append("clothes")
        except Exception:
            job["error"] = traceback.format_exc()[-900:]
        job["state"] = "error" if job["error"] else "done"
        job["stage"] = job["state"]
        job["seconds"]["total"] = round(time.time() - job["t0"], 1)

    @api.middleware("http")
    async def check_key(request: Request, call_next):
        parts = [p for p in request.url.path.split("/") if p]
        if len(parts) < 2 or parts[0] != "k" or parts[1] != key:
            return error(403, "wrong key")
        return await call_next(request)

    # Keeping the GPUs awake while working (own_power.py wake photo 4 / sleep photo / status photo).
    def awake_status():
        until = power.get("until")
        left = max(0.0, until - time.time()) if until else 0.0
        return {"awake": left > 0, "minutes_left": round(left / 60), "machines": power.get("machines", 0) if left > 0 else 0}

    @api.post("/k/{k}/wake")
    def wake(machines: int = 4):
        if not WAKE_ALLOWED:
            return error(403, "wake is switched off on this engine (WAKE_ALLOWED)")
        machines = max(1, min(8, machines))
        until = time.time() + AWAKE_HOURS * 3600
        power["until"] = until
        power["machines"] = machines
        set_awake(machines)
        auto_sleep.spawn(until)
        return awake_status()

    @api.post("/k/{k}/sleep")
    def go_to_sleep():
        power["until"] = None
        power["machines"] = 0
        set_awake(0)
        return awake_status()

    @api.get("/k/{k}/awake")
    def awake():
        return awake_status()

    @api.post("/k/{k}/ready")
    def ready():
        """Answers once a dressing GPU has its model loaded (the others load alongside)."""
        t0 = time.time()
        (FluxDresser() if MODEL == "flux2" else FashnDresser()).warm.remote()
        Framer().warm.remote()
        return {"ready": True, "seconds": round(time.time() - t0, 1)}

    @api.get("/k/{k}/health")
    def health():
        model = {"flux2": "FLUX.2 [dev]: shirt, trousers and shoes in one step", "fashn": "FASHN VTON v1.5",
                 "leffa": "Leffa, FASHN VTON v1.5 for the straight back"}.get(MODEL, MODEL)
        return {"ok": True, "views": len(VIEWS), "model": model,
                "shoes": MODEL == "flux2",                   # the app sends shoes only to an engine that says so
                "busy": any(j["state"] == "running" for j in jobs.values()),
                "garments": {g: sorted(f) for g, f in garments.items()}}

    @api.put("/k/{k}/session/{session}/{view}")
    async def put_photo(session: str, view: str, request: Request):
        if view not in VIEWS:
            return error(404, "not found")
        sessions.setdefault(session, {})[view] = await request.body()
        return {"ok": True}

    @api.put("/k/{k}/garment/{garment}/{face}")
    async def put_garment(garment: str, face: str, request: Request, cut: int = 0):
        """A garment picture. [cut] 1: already cut out (the app's catalogue pictures are, when they are added), so
        not cut out again before dressing."""
        if face not in ("front", "back"):
            return error(404, "not found")
        body = await request.body()
        garments.setdefault(garment, {})[face] = on_white(body)
        originals.setdefault(garment, {})[face] = body
        (pre_cut.add if cut else pre_cut.discard)((garment, face))
        return {"ok": True}

    @api.post("/k/{k}/job")
    async def post_job(request: Request):
        q = json.loads(await request.body() or b"{}")
        session, top, bottom, shoe = q.get("session"), q.get("top"), q.get("bottom"), q.get("shoe")
        words = q.get("words") if isinstance(q.get("words"), dict) else {}     # each item in words (FLUX.2)
        if session not in sessions or "view_0" not in sessions[session]:
            return error(400, "photos not uploaded")
        for g in (top, bottom, shoe):
            if g and g not in garments:
                return error(400, f"garment {g} not uploaded")
        if shoe and MODEL != "flux2":
            return error(400, "this engine cannot put on shoes")
        if not top and not bottom and not shoe:
            return error(400, "no garment chosen")
        name = f"{session}|{top}|{bottom}" + (f"|{shoe}" if shoe else "")
        with lock:
            for j in jobs.values():
                if j["name"] == name and j["state"] != "error":
                    return {"job": j["id"]}
            jid = secrets.token_hex(6)
            jobs[jid] = {"id": jid, "name": name, "session": session, "top": top, "bottom": bottom, "shoe": shoe,
                         "words": words, "state": "running", "stage": "dressing your views", "parts": [], "files": {},
                         "seconds": {}, "error": None, "t0": time.time()}
        threading.Thread(target=run_job, args=(jobs[jid],), daemon=True).start()
        return {"job": jid}

    @api.post("/k/{k}/live")
    async def post_live(request: Request, top: str = "", bottom: str = "", face: str = "front"):
        """Live try-on: dresses one frame (already cut to the person by the phone, 3:4) in what is chosen."""
        photo = await request.body()
        if len(photo) < 1000:
            return error(400, "no photo")
        for g in (top, bottom):
            if g and g not in garments:
                return error(400, f"garment {g} not uploaded")
        if not top and not bottom:
            return error(400, "no garment chosen")
        now = time.time()
        with lock:
            for old in [j for j, v in jobs.items() if v.get("live") and now - v["t0"] > LIVE_KEEP_S]:
                del jobs[old]
            jid = secrets.token_hex(6)
            jobs[jid] = {"id": jid, "name": f"live|{jid}", "live": True, "session": None, "top": top or None,
                         "bottom": bottom or None, "face": "back" if face == "back" else "front", "state": "running",
                         "stage": "dressing", "parts": [], "files": {}, "seconds": {}, "error": None, "t0": now}
        threading.Thread(target=run_live, args=(jobs[jid], photo), daemon=True).start()
        return {"job": jid}

    @api.post("/k/{k}/live-ai/warm")
    def live_ai_warm(machines: int = 1):
        """Live AI opened: its H100s ([machines], at most LIVE_AI_MACHINES) start loading the model now, so the first
        frames do not wait for them."""
        machines = max(1, min(machines, LIVE_AI_MACHINES))
        if machines > 1:
            hold_live_for(machines)
        for _ in range(machines):
            LiveDresser().warm.spawn()
        return {"ok": True}

    live_state = {"held": 0, "extended": 0.0}

    def hold_live_for(machines: int):
        """Holds [machines] H100s running until LIVE_AI_HOLD_S from now, the watcher letting them go after."""
        power["live_until"] = time.time() + LIVE_AI_HOLD_S
        live_state["extended"] = time.time()
        if live_state["held"] != machines:
            hold_live(machines)
            live_state["held"] = machines
        if time.time() - (power.get("live_watch") or 0.0) > 3 * 3600 - 60:
            power["live_watch"] = time.time()
            live_release.spawn()

    @api.post("/k/{k}/live-ai/stop")
    def live_ai_stop():
        """Live AI a little behind stopped: its H100s let go now (off after LIVE_AI_IDLE_S)."""
        power["live_until"] = 0.0
        live_state["held"] = 0
        hold_live(0)
        return {"ok": True}

    @api.post("/k/{k}/live-ai/key")
    async def live_ai_key(request: Request, top: str = "", bottom: str = "", face: str = "front", n: int = 0,
                          gw: int = 0, gh: int = 0, cols: int = 20, rows: int = 36):
        """Live AI a little behind: a key frame (the person cut out, JPEG; X-Crop-Bytes long) and after it the small
        grey frames since the last key frame (a JPEG strip, see LiveDresser.key). Back: the dressed picture (JPEG,
        X-Jpeg-Bytes), the person's alpha (PNG, X-Png-Bytes), then the flow grids."""
        body = await request.body()
        try:
            cut = int(request.headers.get("X-Crop-Bytes", "0"))
        except ValueError:
            cut = 0
        if cut < 1000 or cut > len(body):
            return error(400, "no photo")
        if not (0 <= n <= 64 and 0 <= gw <= 480 and 0 <= gh <= 1080 and 1 <= cols <= 64 and 1 <= rows <= 128):
            return error(400, "bad sizes")
        photo, grays = body[:cut], body[cut:]
        for g in (top, bottom):
            if g and g not in garments:
                return error(400, f"garment {g} not uploaded")
        if not top and not bottom:
            return error(400, "no garment chosen")
        side = "back" if face == "back" else "front"
        t_top = garments[top] if top else None
        t_bottom = garments[bottom] if bottom else None
        t0 = time.time()
        if time.time() - live_state["extended"] > 10 or live_state["held"] != LIVE_AI_MACHINES:
            import asyncio
            await asyncio.to_thread(hold_live_for, LIVE_AI_MACHINES)   # still running: held on (every ten seconds)
        try:
            pic, alpha, meshes = await LiveDresser().key.remote.aio(
                photo, (t_top.get(side) or t_top.get("front")) if t_top else None,
                (t_bottom.get(side) or t_bottom.get("front")) if t_bottom else None, grays, n, gw, gh, cols, rows)
        except Exception as e:
            return error(500, f"Live AI could not dress the frame: {str(e)[-300:]}")
        return Response(pic + alpha + meshes, media_type="application/octet-stream",
                        headers={"X-Seconds": f"{time.time() - t0:.2f}", "X-Jpeg-Bytes": str(len(pic)),
                                 "X-Png-Bytes": str(len(alpha))})

    @api.post("/k/{k}/live-ai")
    async def live_ai(request: Request, top: str = "", bottom: str = "", face: str = "front"):
        """Live AI: one frame (cut to the person by the phone, 3:4) dressed, and the dressed picture straight back."""
        photo = await request.body()
        if len(photo) < 1000:
            return error(400, "no photo")
        for g in (top, bottom):
            if g and g not in garments:
                return error(400, f"garment {g} not uploaded")
        if not top and not bottom:
            return error(400, "no garment chosen")
        side = "back" if face == "back" else "front"
        t_top = garments[top] if top else None
        t_bottom = garments[bottom] if bottom else None
        t0 = time.time()
        try:
            dressed, mask = await LiveDresser().dress.remote.aio(photo,
                                                                 (t_top.get(side) or t_top.get("front")) if t_top else None,
                                                                 (t_bottom.get(side) or t_bottom.get("front")) if t_bottom else None)
        except Exception as e:
            return error(500, f"Live AI could not dress the frame: {str(e)[-300:]}")
        # The dressed JPEG, then the clothes' PNG: X-Jpeg-Bytes says where one ends.
        return Response(dressed + mask, media_type="image/jpeg",
                        headers={"X-Seconds": f"{time.time() - t0:.2f}", "X-Jpeg-Bytes": str(len(dressed))})

    @api.get("/k/{k}/job/{jid}")
    def get_job(jid: str):
        j = jobs.get(jid)
        if j is None:
            return error(404, "not found")
        out = {k: j[k] for k in ("id", "state", "stage", "parts", "seconds", "error")}
        if j.get("instructions"):
            out["instructions"] = j["instructions"]      # what FLUX.2 was told, per side (to check the words)
        return out

    @api.get("/k/{k}/job/{jid}/file/{name}")
    def get_file(jid: str, name: str):
        j = jobs.get(jid)
        view = name[:-4] if name.endswith((".jpg", ".png")) else name
        if j is None or view not in j["files"]:
            return error(404, "not found")
        return Response(j["files"][view], media_type="image/png" if name.endswith(".png") else "image/jpeg")

    return api
