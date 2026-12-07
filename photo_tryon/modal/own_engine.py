"""The "Your own clothes" engine on Modal: the wearer's photo plus a photo of their own garment (laid flat or on a
hanger), dressed with FASHN VTON v1.5.

A Modal app of its own, with its own address and the photo engine's key. Everything it is given or makes is kept
in the volume "photo-tryon-own-clothes" and the job records in a Modal Dict, so a restart loses nothing.
    Deploy:   python -m modal deploy own_engine.py
    Address:  python engine_key.py own

How (as tested on 2026-11-21 in own_garment_test.py):
  - the garment is cut out of its background (rembg, isnet-general-use), largest piece only, cropped and put on a
    white 768 x 1024 page, like a product photo (dressed as taken, the background became part of the garment);
  - the person's photo is cropped to them as the photo engine does, but past the photo's edge the picture is
    mirrored and blurred, not smeared;
  - FASHN dresses it in "flat-lay" mode: "tops", "bottoms" or "one-pieces".

API, everything under /k/<key>:
    GET  /health
    POST /warm                            wakes the dressing GPU (the app calls it when the module opens)
    POST /wake                            keeps the GPU awake for 2 hours (own_power.py wake), then it sleeps
    POST /sleep                           lets it sleep again now (own_power.py sleep)
    GET  /awake                           {"awake", "minutes_left"}
    POST /ready                           answers once the GPU has its model loaded
    PUT  /person/<session>                the wearer's photo; answers with it cropped (JPEG)
    PUT  /garment/<id>/<front|back>       a photo of the garment; answers with the cut-out on white (JPEG)
    PUT  /garment-cut/<id>/<front|back>   a cut-out made before (the phone keeps them): stored as it is
    POST /job  {"session", "garment", "category": tops|bottoms|one-pieces, "back_session"?}   -> {"job"}
                                          with back_session (the wearer's back photo) and the garment's back,
                                          the back is dressed too, after the front
    GET  /job/<job>                       {"state": running | done | error, "stage", "error", "elapsed", "views"}
    GET  /job/<job>/file/dressed.jpg      the front; dressed_back.jpg the back, when "views" has it
"""
import io
import os
import secrets
import time
import traceback

import modal

app = modal.App("photo-tryon-own-clothes")
store = modal.Volume.from_name("photo-tryon-own-clothes", create_if_missing=True)
leffa_weights = modal.Volume.from_name("photo-tryon-leffa-weights")
jobs = modal.Dict.from_name("photo-tryon-own-jobs", create_if_missing=True)
power = modal.Dict.from_name("photo-tryon-own-power", create_if_missing=True)   # "until": when a wake runs out
AWAKE_HOURS = 2                  # a wake lasts this long at most, so a forgotten one cannot use up the credit
CATEGORIES = ("tops", "bottoms", "one-pieces")
PERSON_MIN, HEAD_MIN = 4000, 150   # a wearer's photo needs this much body and head (pixels at 384 x 512);
                                   # measured: a person 24275 / 1727, a shirt laid flat 22410 / 0
LEGS_MIN = 1000                    # and this much below the waist (trousers, skirt, dress, legs, shoes): head
                                   # to feet, not a face or a top half; measured: a person 7095 + 920 (legs)
MASKLESS = False                 # FASHN's segmentation_free; False clears the old garment first (tested: no
                                 # old shirt tail or wrist band showing, so it is the default)

# fashn_all_views.py's image (FASHN + rembg with its isnet model) and the photo engine's Leffa image, copied
# exactly so Modal reuses both.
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
leffa_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "accelerate", "diffusers", "transformers", "einops", "fvcore",
                 "omegaconf", "onnxruntime", "opencv-python-headless", "pycocotools", "av", "config", "cloudpickle",
                 "peft", "safetensors", "scikit-image", "scipy", "timm", "pyyaml", "psutil", "huggingface_hub", "pillow",
                 "matplotlib", "pandas", "imageio", "tqdm", "regex", "torchmetrics")
    .run_commands("git clone --depth 1 https://github.com/franciszzj/Leffa /leffa")
)
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]", "pillow")


def jpeg(picture, quality=92) -> bytes:
    out = io.BytesIO()
    picture.convert("RGB").save(out, "JPEG", quality=quality)
    return out.getvalue()


@app.cls(image=leffa_image, volumes={"/ckpts": leffa_weights}, cpu=2.0, memory=4096, timeout=300,
         scaledown_window=300, max_containers=4)
class Cropper:
    """The wearer's photo cropped to them, 768 x 1024, with the margin the photo engine gives."""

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
    def crop(self, photo: bytes) -> tuple:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
        from leffa_utils.utils import resize_and_center
        picture = ImageOps.exif_transpose(Image.open(io.BytesIO(photo))).convert("RGB")
        w, h = picture.size
        scale = min(384 / w, 512 / h)
        ox, oy = (384 - w * scale) / 2, (512 - h * scale) / 2
        parse, _ = self.parsing(resize_and_center(picture, 768, 1024).resize((384, 512)))
        labels = np.array(parse.resize((384, 512), Image.NEAREST))
        ys, xs = np.where(labels != 0)
        head = int(np.isin(labels, (1, 2, 11)).sum())          # hat, hair, face: seen from the front or the back
        legs = int(np.isin(labels, (5, 6, 7, 9, 10, 12, 13)).sum())     # skirt, pants, dress, shoes, legs
        counts = np.bincount(labels.ravel(), minlength=20)
        info = f"person={len(ys)} head={head} legs={legs} " + " ".join(f"{i}:{c}" for i, c in enumerate(counts) if i and c)
        if len(ys) < PERSON_MIN or head < HEAD_MIN:
            raise ValueError("No person found in this photo. Stand head to feet, facing the camera, and try again.")
        if legs < LEGS_MIN:
            raise ValueError("All of you is not in this photo. It needs you head to feet.")
        x0, x1 = (xs.min() - ox) / scale, (xs.max() - ox) / scale
        y0, y1 = (ys.min() - oy) / scale, (ys.max() - oy) / scale
        height = (y1 - y0) * 1.12
        width = max(height * 0.75, (x1 - x0) * 1.1)
        height = width / 0.75
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = [int(cx - width / 2), int(cy - height / 2), int(cx + width / 2), int(cy + height / 2)]
        arr = np.asarray(picture)
        # Past the photo's edge: the picture mirrored and strongly blurred, so the border reads as out-of-focus
        # room rather than the streaks that repeating the last row and column made.
        left, top = max(0, -box[0]), max(0, -box[1])
        right, bottom = max(0, box[2] - w), max(0, box[3] - h)
        if left or top or right or bottom:
            padded = cv2.copyMakeBorder(arr, top, bottom, left, right, cv2.BORDER_REFLECT_101)
            inside = np.zeros(padded.shape[:2], np.float32)
            inside[top:top + h, left:left + w] = 1
            inside = cv2.GaussianBlur(inside, (0, 0), 6)[..., None]
            blurred = cv2.GaussianBlur(padded, (0, 0), 18)
            arr = (padded * inside + blurred * (1 - inside)).clip(0, 255).astype(np.uint8)
            box = [box[0] + left, box[1] + top, box[2] + left, box[3] + top]
        out = Image.fromarray(arr[box[1]:box[3], box[0]:box[2]]).resize((768, 1024), Image.LANCZOS)
        return jpeg(out, 95), info


@app.cls(image=fashn_image, gpu=["L4", "A10G"], timeout=600, scaledown_window=300, max_containers=4)
class Dresser:
    """FASHN and the garment cutter, loaded once per container."""

    @modal.enter()
    def load(self):
        from fashn_vton import TryOnPipeline
        from rembg import new_session
        self.pipe = TryOnPipeline(weights_dir="/weights", device="cuda")
        self.cutter = new_session("isnet-general-use")

    @modal.method()
    def warm(self) -> str:
        return "ok"

    @modal.method()
    def cut(self, photo: bytes) -> bytes:
        """The garment cut out of its background (largest piece only), cropped, on a white 768 x 1024 page."""
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
        from rembg import remove
        picture = ImageOps.exif_transpose(Image.open(io.BytesIO(photo))).convert("RGB")
        picture.thumbnail((1600, 1600), Image.LANCZOS)
        alpha = np.array(remove(picture, session=self.cutter, only_mask=True).convert("L"), np.float32) / 255
        pieces, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8))
        if pieces < 2:
            raise ValueError("No garment found in the photo. Lay it on a plain surface that contrasts with it.")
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
        return jpeg(page, 95)

    @modal.method()
    def dress(self, person: bytes, garment: bytes, category: str, maskless: bool = MASKLESS) -> bytes:
        """FASHN with the photo engine's settings, the garment as a flat-lay product photo. maskless=False lets FASHN
        clear the old garment's whole area first, so a longer old shirt or long old sleeves do not show."""
        from PIL import Image
        picture = self.pipe(person_image=Image.open(io.BytesIO(person)).convert("RGB"),
                            garment_image=Image.open(io.BytesIO(garment)).convert("RGB"),
                            category=category, garment_photo_type="flat-lay", num_samples=1,
                            num_timesteps=30, guidance_scale=1.5, seed=42, segmentation_free=maskless).images[0]
        return jpeg(picture.resize((768, 1024), Image.LANCZOS))


def path(kind: str, name: str) -> str:
    return f"/o/{kind}/{name}.jpg"


def read(kind: str, name: str) -> bytes | None:
    p = path(kind, name)
    if not os.path.exists(p):
        store.reload()                         # written by another container since this one last looked
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return f.read()


def write(kind: str, name: str, data: bytes) -> None:
    os.makedirs(f"/o/{kind}", exist_ok=True)
    with open(path(kind, name), "wb") as f:
        f.write(data)
    store.commit()


@app.function(image=web_image, volumes={"/o": store}, cpu=0.5, memory=1024, timeout=900)
def run_job(jid: str, session: str, garment: str, category: str, maskless: bool = MASKLESS,
            back_session: str = None) -> None:
    """One dressing, as a Modal task of its own; its record lives in the jobs Dict. The front first; then, given
    the wearer's back photo and with the garment's back in, the back (a failed back still leaves the front)."""
    rec = jobs[jid]

    def update(**changes):
        rec.update(changes)
        jobs[jid] = rec
    try:
        update(stage="dressing your front")
        person, cloth = read("people", session), read("garments", f"{garment}_front")
        write("results", jid, Dresser().dress.remote(person, cloth, category, maskless))
        views = ["front"]
        back_person = read("people", back_session) if back_session else None
        back_cloth = read("garments", f"{garment}_back") if back_person else None
        if back_person and back_cloth:
            update(stage="dressing your back")
            try:
                write("results", f"{jid}_back", Dresser().dress.remote(back_person, back_cloth, category, maskless))
                views.append("back")
            except Exception:
                update(back_error=traceback.format_exc()[-600:])
        update(state="done", stage="done", views=views, seconds=round(time.time() - rec["t0"], 1))
    except Exception:
        update(state="error", stage="error", error=traceback.format_exc()[-600:])


def set_awake(on: bool) -> None:
    """One dressing GPU (and one cropper) kept running while on; off, they shut down after their idle minutes.
    Deploying the engine again also turns it off (Modal goes back to the settings in the code)."""
    for cls in (Dresser, Cropper):
        cls().update_autoscaler(min_containers=1 if on else 0)


@app.function(image=web_image, cpu=0.125, memory=256, timeout=(AWAKE_HOURS + 1) * 3600)
def auto_sleep(until: float) -> None:
    """Waits out a wake, then lets the GPU sleep, unless a newer wake (or a sleep) has changed the time since."""
    time.sleep(max(0.0, until - time.time()))
    if power.get("until") == until:
        set_awake(False)
        power["until"] = None
        print(f"{AWAKE_HOURS} hours up: the GPU may sleep again")


@app.function(image=web_image, secrets=[modal.Secret.from_name("photo-tryon-key")], volumes={"/o": store},
              cpu=1.0, memory=1024, max_containers=1, scaledown_window=600, timeout=900)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    key = os.environ["TRYON_KEY"]
    api = FastAPI()

    def error(code, message):
        return JSONResponse({"error": message}, status_code=code)

    def safe(name: str) -> bool:
        return 0 < len(name) <= 80 and all(c.isalnum() or c in "-_" for c in name)

    @api.middleware("http")
    async def check_key(request: Request, call_next):
        parts = [p for p in request.url.path.split("/") if p]
        if len(parts) < 2 or parts[0] != "k" or parts[1] != key:
            return error(403, "wrong key")
        return await call_next(request)

    @api.get("/k/{k}/health")
    def health():
        return {"ok": True, "model": "FASHN VTON v1.5", "categories": list(CATEGORIES)}

    @api.post("/k/{k}/warm")
    def warm():
        for cls in (Dresser, Cropper):
            try:
                cls().warm.spawn()
            except Exception:
                print("warm-up not started:", traceback.format_exc()[-300:])
        return {"ok": True}

    def awake_status():
        until = power.get("until")
        left = max(0.0, until - time.time()) if until else 0.0
        return {"awake": left > 0, "minutes_left": round(left / 60)}

    @api.post("/k/{k}/wake")
    def wake():
        until = time.time() + AWAKE_HOURS * 3600
        power["until"] = until
        set_awake(True)
        auto_sleep.spawn(until)
        return awake_status()

    @api.post("/k/{k}/sleep")
    def go_to_sleep():
        power["until"] = None
        set_awake(False)
        return awake_status()

    @api.get("/k/{k}/awake")
    def awake():
        return awake_status()

    @api.post("/k/{k}/ready")
    def ready():
        t0 = time.time()
        Dresser().warm.remote()
        Cropper().warm.remote()
        return {"ready": True, "seconds": round(time.time() - t0, 1)}

    @api.put("/k/{k}/person/{session}")
    async def put_person(session: str, request: Request):
        if not safe(session):
            return error(400, "bad name")
        data = await request.body()
        try:
            cropped, info = Cropper().crop.remote(data)
        except ValueError as e:
            return error(422, str(e))
        except Exception as e:
            return error(422, f"That photo could not be read: {e}")
        write("people", session, cropped)
        return Response(cropped, media_type="image/jpeg", headers={"X-Parse": info})

    @api.put("/k/{k}/garment/{gid}/{face}")
    async def put_garment(gid: str, face: str, request: Request):
        if not safe(gid) or face not in ("front", "back"):
            return error(400, "bad name")
        data = await request.body()
        try:
            cut = Dresser().cut.remote(data)
        except Exception as e:
            message = str(e) if "No garment found" in str(e) else "The garment could not be cut out of that photo."
            return error(422, message)
        write("garments", f"{gid}_{face}", cut)
        return Response(cut, media_type="image/jpeg")

    @api.put("/k/{k}/garment-cut/{gid}/{face}")
    async def put_garment_cut(gid: str, face: str, request: Request):
        if not safe(gid) or face not in ("front", "back"):
            return error(400, "bad name")
        write("garments", f"{gid}_{face}", await request.body())
        return {"ok": True}

    @api.post("/k/{k}/job")
    def post_job(q: dict):
        session, garment, category = q.get("session") or "", q.get("garment") or "", q.get("category")
        if category not in CATEGORIES:
            return error(400, "category must be tops, bottoms or one-pieces")
        if not safe(session) or read("people", session) is None:
            return error(400, "photo not uploaded")
        if not safe(garment) or read("garments", f"{garment}_front") is None:
            return error(400, "garment not uploaded")
        back = q.get("back_session") or None
        if back is not None and (not safe(back) or read("people", back) is None):
            return error(400, "back photo not uploaded")
        jid = secrets.token_hex(6)
        jobs[jid] = {"state": "running", "stage": "starting", "error": None, "t0": time.time()}
        run_job.spawn(jid, session, garment, category, bool(q.get("maskless", MASKLESS)), back)
        return {"job": jid}

    @api.get("/k/{k}/job/{jid}")
    def get_job(jid: str):
        j = jobs.get(jid)
        if j is None:
            return error(404, "not found")
        return {"id": jid, "state": j["state"], "stage": j["stage"], "error": j["error"],
                "elapsed": round(time.time() - j["t0"], 1), "views": j.get("views", [])}

    @api.get("/k/{k}/job/{jid}/file/{name}")
    def get_file(jid: str, name: str):
        names = {"dressed.jpg": jid, "dressed_back.jpg": f"{jid}_back"}
        data = read("results", names[name]) if name in names and safe(jid) else None
        if data is None:
            return error(404, "not found")
        return Response(data, media_type="image/jpeg")

    return api
