"""Full-outfit video try-on on Modal: a top, trousers and shoes on a short video (record, then dress; not live).

A Modal app of its own ("photo-tryon-outfit-video"): the photo engine (engine.py) and the MagicTryOn video engine
(video_engine.py) are not touched, and stay as they are. The phone app reaches it through web() (the end of this
file; the app's local.properties "outfitVideoEngine"); from this computer, outfit_video_run.py.

The pipeline (reports/Full outfit video try on models.md):
  1. 81 frames from the video (at most 10 s), cropped round the person to 624 x 832, as video_engine.py does, and
     the same crop at 768 x 1024 for the key frames. Each frame's body-part map and pose points (Leffa's helpers).
  2. Key frames: the frame that faces the camera best, and a frame of the back if the person turns round for a
     while. Each is dressed by FLUX.2 [dev] with the photo engine's own pieces, called by name (the garments cut
     out and described, the outfit picture, the instruction, FLUX.2, then Framer.keep puts the face, hair and room
     back): the same steps as a Photo Try-On view.
  3. A mask per frame: what may change. The body from the neck down (clothes, arms, legs, feet) and MARGIN pixels
     round it, for clothes looser than the wearer's own; never the face, hair, hands or a bag, and never the room
     beside the head. The key frames get no mask: VACE keeps them as they are.
  4. Wan2.1-VACE (14B, or 1.3B for a cheap check) fills the masked parts of every frame (grey in its input), from
     the dressed key frames in the video itself and the garment pictures as references.
  5. The original frame everywhere but the clothes and body (old or new) inside the mask, with a soft edge; VACE's
     light matched to the frame's on a ring round the mask.

Once, to put VACE's files into a Modal volume (about 82 GB; no token needed, the models are public):
    python -m modal run outfit_video_engine.py::fetch_weights
Dress a video (from this folder; garments by their catalogue id):
    python outfit_video_run.py <video.mp4> --top shirt_black_buttondown --bottom khaki_chinos --shoe shoe_slipon_brown

Wan2.1-VACE (github.com/ali-vilab/VACE, huggingface.co/Wan-AI) is Apache-2.0. FLUX.2 [dev] is non-commercial.
"""
import io
import json
import os
import re
import secrets
import threading
import time
import traceback
from pathlib import Path

import modal

app = modal.App("photo-tryon-outfit-video")
leffa_weights = modal.Volume.from_name("photo-tryon-leffa-weights")
vace_weights = modal.Volume.from_name("photo-tryon-vace-weights", create_if_missing=True)
runs = modal.Volume.from_name("photo-tryon-outfit-runs", create_if_missing=True)
# The photo engine's FLUX.2 volume, mounted on the job only to see what its text reader read before (kept there).
flux2_vol = modal.Volume.from_name("flux2-weights", create_if_missing=True)
FLUX2_ROOT = "/flux2"

PHOTO_ENGINE = "photo-tryon-engine"        # the deployed photo engine, whose FLUX.2 pieces dress the key frames
VACE_14B = "/vace/14b"                     # the whole diffusers repo (75 GB: its main file stored at full size)
VACE_14B_HALF = "/vace/14b-bf16"           # the main file at half size, made once by fetch_weights (32 GB)
RUNS_ROOT = "/r"                           # where the runs volume is mounted (a temporary folder in the local check)
VACE_1B = "/vace/1.3b"                     # the small model's main file only; it shares the 14B's reader and decoder
# The speed add-on: lightx2v's 4-step, no-CFG distillation of Wan2.1-T2V-14B (VACE-14B is that model plus its own
# VACE blocks), merged once into a copy of the half-size main file by make_fast_weights, so a start loads it as it is.
VACE_14B_FAST = "/vace/14b-bf16-lightx2v"
LIGHTX2V = ("lightx2v/Wan2.1-Distill-Loras", "wan2.1_t2v_14b_lora_rank64_lightx2v_4step.safetensors")
FAST_SHIFT = 5.0                           # lightx2v's own sample_shift for the 4-step add-on (no CFG: guidance 1)

FRAMES = 81                                # VACE's clip length, as MagicTryOn's: about 8 frames a second for 10 s
W, H = 624, 832                            # the crop, as video_engine.py
BIG_W, BIG_H = 768, 1024                   # the key frames for FLUX.2, as the photo engine's framed photos
GEN_W, GEN_H = 576, 768                    # what VACE draws: 3:4, near the 832 x 480 it was trained at
MAX_SECONDS = 10.5
LONGEST = 1920                             # a frame's longer side is shrunk to this first, when larger
PARTS = 3                                  # machines that read the frames at once (8 until 2026-12-06: each L4
                                           # spends ~50 s starting, so 8 cost ~$0.15 a read for ~10 s saved)
# Machines started early and let go soon (step 3 of the 5-minute plan, 2026-12-06). Idle machines are billed: VACE's
# H100 and eight L4s idling 60 s each were about $0.2 of a $0.57 test.
FLUX_IDLE_S = 30                           # FLUX.2's H100 (the photo engine's own waits 120 s)
VACE_IDLE_S = 45                           # VACE's H100: covers the wait from its early start to its work
PREP_IDLE_S = 15                           # the L4s that read frames
# Machines start on events, not fixed timers (2026-12-06, before step 4): a new outfit first needs FLUX.2's 48 GB
# text reader (80-100 s), and a person who turns needs two FLUX.2 machines (front and back at once). Timers set for
# one key frame and no reader let FLUX.2 and VACE load, wait, shut down and load again. Now: the words are read
# while the video is read; FLUX.2 starts at once if no reader is needed, else when the video is read (one machine
# per key frame); one L4 when the first key frame is dressed; VACE when all are.
FLUX_LOAD_S = 60                           # FLUX.2's H100 from start to ready (64 GB), about
VACE_LOAD_S = 35                           # VACE's H100 from start to ready, about
READER_IDLE_S = 60                         # the photo engine's PromptReader waits this long after its work
PREP_LEAD_S = 25                           # the eight L4s start this long before VACE should be done (load in ~20 s)
STEP_SECONDS = {"14b-fast": 10.5, "14b": 17.5, "1.3b": 3.0}   # VACE's seconds a step on an H100, VAE included
# Modal's prices a second (2026), for the cost line printed after each run: an estimate (the balance is the truth).
RATES = {"h100": 0.001097, "l4": 0.000222, "core": 0.0000131, "gib": 0.00000222}
HEAD = (1, 2, 3, 11)                       # body-part labels of hat, hair, sunglasses, face: never changed
NECK = 18                                  # the parser's neck (a beard below the chin is often called neck)
BAG = 16
PERSON_REACH = 0.04                        # of the person's height: how far a parted piece may be and still count
CUFF_PX = 10                               # px past where the kept hand starts that a cuff may still be drawn
# Where the kept hand starts and how much room round the wrist stays free, both in forearm lengths from the wrist
# point. 2026-12-06 (test10) the hand was kept from 0.15 before the wrist and the room locked from 10 px past that:
# VACE had no room for a cuff and drew three-quarter sleeves, and the put-back laid the bare wrist over the rest.
# The old behaviour: HAND_FROM = -0.15, CUFF_ROOM = 0.0.
HAND_FROM = 0.0                            # the kept hand starts at the wrist point (the wrist above it is redrawn)
CUFF_ROOM = 0.25                           # past the wrist point, room beside the hand stays free for a cuff
CUFF_REACH = 0.6                           # but only this close to the wrist point (else a flap could hang wide)
ROOM_FROM = -0.15                          # elsewhere the room is locked from here on (+ CUFF_PX), as in test10
# A garment's colour checked on its picture (2026-12-06: black jeans, L* 13 and no colour, were "dark grey, slightly
# faded" to the reader twice, and FLUX.2 and VACE drew mid-grey jeans as told).
NEUTRAL_CHROMA = 6.0                       # Lab chroma under which a garment's picture has no colour
BLACK_LIGHTNESS = 22.0                     # L* (0-100) under which such a garment is black, whatever was said
EVEN_DARK = 32.0                           # and with 90 % of it under this L*, it is not faded either
WORDS_VERSION = 2                          # in the key frames' store key: key frames dressed with older words not reused
ARMS = (14, 15)                            # bare arms and hands
MARGIN = 15                                # px (of 832): how far past the body the clothes may be drawn
# The loose mask (envelope_mask): how far past the body and its old clothes it reaches all round, and how far up and
# down (of the person's height) each side edge reaches the widest point near it, so the edge does not trace the old
# clothes' hem, slits or flaps.
ENVELOPE_MARGIN = 36
ENVELOPE_REACH = 0.12
FRONT_FACING = 0.35                        # a frame faces the camera when this much of the head is face
BACK_FACING = 0.08                         # ... and shows the back when less than this is
KEY_HEAD_MATCH = 0.5                       # FLUX.2 kept the head where it was (overlap): the key frame lines up
GUIDANCE, FLOW_SHIFT, SEED = 5.0, 3.0, 42
STEPS = 30
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
            "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
            "三条腿，背景人很多，倒着走")                # Wan's own negative prompt

# The same as video_engine.py's, so Modal reuses the one already built.
leffa_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "accelerate", "diffusers", "transformers", "einops", "fvcore",
                 "omegaconf", "onnxruntime", "opencv-python-headless", "pycocotools", "av", "config", "cloudpickle",
                 "peft", "safetensors", "scikit-image", "scipy", "timm", "pyyaml", "psutil", "huggingface_hub", "pillow",
                 "matplotlib", "pandas", "imageio", "tqdm", "regex", "torchmetrics")
    .run_commands("git clone --depth 1 https://github.com/franciszzj/Leffa /leffa")
)
vace_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "diffusers==0.37.1", "transformers==4.57.6",
                 "accelerate>=1.10,<1.13", "safetensors", "sentencepiece", "protobuf", "ftfy", "pillow", "numpy<2",
                 "opencv-python-headless==4.11.0.86", "imageio==2.37.0", "imageio-ffmpeg==0.6.0")
)
# The job itself, on a plain CPU: the photo engine's instruction words come from engine.py itself.
work_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy<2", "pillow", "opencv-python-headless==4.11.0.86", "imageio==2.37.0", "imageio-ffmpeg==0.6.0")
    .add_local_python_source("engine")
)


class VideoProblem(Exception):
    """A problem with the video itself, told to the user as it is."""


@app.function(image=vace_image, volumes={"/vace": vace_weights}, cpu=8.0, memory=65536, timeout=3 * 3600)
def fetch_weights(small: bool = True):
    """Downloads Wan2.1-VACE 14B and 1.3B from Hugging Face into the volume, once, and keeps the 14B's main file
    at half size too (bfloat16, as it runs), so a start reads 32 GB instead of 63. small=False (--no-small) skips
    the 1.3B (only used by --size 1.3b checks)."""
    import torch
    from huggingface_hub import snapshot_download
    t0 = time.time()
    snapshot_download("Wan-AI/Wan2.1-VACE-14B-diffusers", local_dir=VACE_14B)
    vace_weights.commit()
    print(f"14B fetched in {time.time() - t0:.0f} s")
    if small:
        snapshot_download("Wan-AI/Wan2.1-VACE-1.3B-diffusers", local_dir=VACE_1B,
                          ignore_patterns=["text_encoder/*", "vae/*", "*.md", "assets/*"])
        vace_weights.commit()
        print(f"1.3B fetched at {time.time() - t0:.0f} s")
    if not os.path.exists(f"{VACE_14B_HALF}/transformer/config.json"):
        from diffusers import WanVACETransformer3DModel
        model = WanVACETransformer3DModel.from_pretrained(VACE_14B, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                          low_cpu_mem_usage=True)
        model.save_pretrained(f"{VACE_14B_HALF}/transformer", max_shard_size="5GB")
        vace_weights.commit()
        print(f"14B kept at half size at {time.time() - t0:.0f} s")
    for root in (VACE_14B, VACE_1B, VACE_14B_HALF) if small else (VACE_14B, VACE_14B_HALF):
        size = sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file())
        print(f"{root}: {size / 1e9:.1f} GB")


# The add-on's layer names (Wan's own, as ComfyUI uses them) -> the diffusers names of the same layers.
LIGHTX2V_NAMES = [
    (r"blocks\.(\d+)\.self_attn\.([qkv])$", r"blocks.\1.attn1.to_\2"),
    (r"blocks\.(\d+)\.self_attn\.o$", r"blocks.\1.attn1.to_out.0"),
    (r"blocks\.(\d+)\.self_attn\.norm_([qk])$", r"blocks.\1.attn1.norm_\2"),
    (r"blocks\.(\d+)\.cross_attn\.([qkv])$", r"blocks.\1.attn2.to_\2"),
    (r"blocks\.(\d+)\.cross_attn\.o$", r"blocks.\1.attn2.to_out.0"),
    (r"blocks\.(\d+)\.cross_attn\.norm_([qk])$", r"blocks.\1.attn2.norm_\2"),
    (r"blocks\.(\d+)\.ffn\.0$", r"blocks.\1.ffn.net.0.proj"),
    (r"blocks\.(\d+)\.ffn\.2$", r"blocks.\1.ffn.net.2"),
    (r"blocks\.(\d+)\.norm3$", r"blocks.\1.norm2"),
    (r"head\.head$", "proj_out"),
    (r"patch_embedding$", "patch_embedding"),
    (r"text_embedding\.0$", "condition_embedder.text_embedder.linear_1"),
    (r"text_embedding\.2$", "condition_embedder.text_embedder.linear_2"),
    (r"time_embedding\.0$", "condition_embedder.time_embedder.linear_1"),
    (r"time_embedding\.2$", "condition_embedder.time_embedder.linear_2"),
    (r"time_projection\.1$", "condition_embedder.time_proj"),
]
LIGHTX2V_PARTS = {".lora_down.weight": "down", ".lora_up.weight": "up", ".diff": "diff", ".diff_b": "diff_b"}


def lightx2v_plan(keys) -> tuple[dict, list]:
    """The add-on's tensor names -> ({diffusers tensor name: {part: add-on name}}, names it could not place).
    A layer's weight gets up @ down (or diff) added, its bias diff_b."""
    import re
    plan, unknown = {}, []
    for key in keys:
        name = key[len("diffusion_model."):] if key.startswith("diffusion_model.") else key
        suffix = next((s for s in LIGHTX2V_PARTS if name.endswith(s)), None)
        layer = name[:-len(suffix)] if suffix else None
        target = next((re.sub(p, r, layer) for p, r in LIGHTX2V_NAMES if layer and re.search(p, layer)), None)
        if target is None:
            unknown.append(key)
            continue
        part = LIGHTX2V_PARTS[suffix]
        plan.setdefault(f"{target}.{'bias' if part == 'diff_b' else 'weight'}", {})[part] = key
    return plan, unknown


def bf16_stochastic(value, seed: int):
    """[value] (float32) to bfloat16, rounded up or down at random in proportion to how near each side is, so a change
    smaller than bfloat16's step is kept on average instead of being rounded away (as a plain .to(bfloat16) does)."""
    import torch
    bits = value.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=torch.Generator().manual_seed(seed))
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


def attach_lightx2v(transformer, lora: dict, strength: float = 1.0) -> int:
    """Adds the add-on's low-rank pairs to their layers while they run: out + strength * (x @ down.T) @ up.T, exact
    (merged into the bfloat16 weights, about 40% of their change was rounded away), in each layer's own precision.
    The transformer must already be on its GPU. Returns how many layers got one."""
    plan, unknown = lightx2v_plan(lora.keys())
    if unknown:
        raise RuntimeError(f"{len(unknown)} add-on tensors match no layer, e.g. {unknown[:5]}")
    modules = dict(transformer.named_modules())
    count = 0
    for name, parts in plan.items():
        if "up" not in parts:
            continue
        module = modules[name.rsplit(".", 1)[0]]
        # Each layer's own precision: diffusers keeps some of Wan's layers (the time embedder) at full size while the
        # rest are half size, and a full-size result fed to a half-size layer stops the run (2026-12-06).
        down = lora[parts["down"]].to(module.weight.device, module.weight.dtype)
        up = (lora[parts["up"]].float() * strength).to(module.weight.device, module.weight.dtype)
        if (up.shape[0], down.shape[1]) != tuple(module.weight.shape):
            raise RuntimeError(f"{name}: add-on {tuple(up.shape)} @ {tuple(down.shape)} does not fit {tuple(module.weight.shape)}")
        module.register_forward_hook(_low_rank(down, up))
        count += 1
    return count


def _low_rank(down, up):
    def hook(module, args, out):
        return out + ((args[0].to(down.dtype) @ down.t()) @ up.t()).to(out.dtype)
    return hook


def lightx2v_scheduler(cls, shift: float = FAST_SHIFT):
    """[cls] (diffusers' FlowMatchEulerDiscreteScheduler) on lightx2v's own timesteps: N steps at 1, (N-1)/N, ...
    1/N before the shift (4 steps: 1000, 937.5, 833, 625 after it), as lightx2v's step-distill sampler (plain Euler)
    takes them. diffusers' own spacing for N steps ends near 0 instead, which the add-on was not trained on."""
    sched = cls(num_train_timesteps=1000, shift=shift)
    plain = sched.set_timesteps

    def set_timesteps(num_inference_steps=None, device=None, **kwargs):
        n = int(num_inference_steps)
        return plain(sigmas=[1.0 - k / n for k in range(n)], device=device)
    sched.set_timesteps = set_timesteps
    return sched


@app.function(image=vace_image, volumes={"/vace": vace_weights}, cpu=4.0, memory=32768, timeout=3600)
def make_fast_weights(strength: float = 1.0, pairs: bool = False):
    """Once, on a CPU: fetches the lightx2v add-on (631 MB, public, kept at /vace/lora) and writes a copy of the
    half-size main file (VACE_14B_FAST, about 35 GB) with the add-on's small parts merged in (biases, norms, the patch
    and output layers: its .diff / .diff_b), rounded at random so their change is kept on average. Its low-rank pairs
    are added while VACE runs (attach_lightx2v), unless pairs=True merges them too. Every tensor must land on a layer
    of the same shape, or nothing is used: merged.json, written last, marks the copy ready."""
    import shutil
    import zlib

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file
    t0 = time.time()
    lora_path = hf_hub_download(LIGHTX2V[0], LIGHTX2V[1], local_dir="/vace/lora")
    vace_weights.commit()
    lora = load_file(lora_path)
    plan, unknown = lightx2v_plan(lora.keys())
    if unknown:
        raise RuntimeError(f"{len(unknown)} add-on tensors match no layer, e.g. {unknown[:5]}")
    src = Path(f"{VACE_14B_HALF}/transformer")
    index = json.loads((src / "diffusion_pytorch_model.safetensors.index.json").read_text())
    missing = [t for t in plan if t not in index["weight_map"]]
    if missing:
        raise RuntimeError(f"{len(missing)} layers are not in VACE, e.g. {missing[:5]}")
    print(f"add-on: {len(lora)} tensors onto {len(plan)} of VACE's tensors; fetched in {time.time() - t0:.0f} s")
    part_dir = Path(f"{VACE_14B_FAST}/transformer")
    shutil.rmtree(VACE_14B_FAST, ignore_errors=True)
    part_dir.mkdir(parents=True)
    merged, left, kept = 0, 0, []
    for shard in sorted(set(index["weight_map"].values())):
        tensors = load_file(str(src / shard))
        for name in [n for n in plan if index["weight_map"][n] == shard]:
            parts, base = plan[name], tensors[name]
            w = base.float()
            want = torch.zeros_like(w)
            if "up" in parts:
                up, down = lora[parts["up"]].float(), lora[parts["down"]].float()
                if up.shape[0] * down.shape[1] != w.numel():
                    raise RuntimeError(f"{name}: add-on {tuple(up.shape)} @ {tuple(down.shape)} does not fit {tuple(w.shape)}")
                if pairs:
                    want += (up @ down).reshape(w.shape)
                    merged += 2
                else:
                    left += 2
            for part in ("diff", "diff_b"):
                if part in parts:
                    d = lora[parts[part]].float()
                    if d.shape != w.shape:
                        raise RuntimeError(f"{name}: add-on {part} {tuple(d.shape)} does not fit {tuple(w.shape)}")
                    want += d
                    merged += 1
            if not want.any():
                continue
            new = bf16_stochastic(w + strength * want, zlib.crc32(name.encode()))
            got = new.float() - w
            kept.append((name, float((got * want).sum() / (strength * (want * want).sum()))))
            tensors[name] = new
        save_file(tensors, str(part_dir / shard), metadata={"format": "pt"})
        print(f"{shard} written at {time.time() - t0:.0f} s")
        del tensors
    if merged + left != len(lora):
        raise RuntimeError(f"only {merged + left} of the add-on's {len(lora)} tensors were placed")
    for f in ("config.json", "diffusion_pytorch_model.safetensors.index.json"):
        shutil.copyfile(src / f, part_dir / f)
    share = [k for _, k in kept]
    (part_dir.parent / "merged.json").write_text(json.dumps(
        {"add_on": "/".join(LIGHTX2V), "strength": strength, "pairs_merged": pairs, "rounding": "stochastic",
         "merged_tensors": merged, "pairs_at_run_time": left // 2, "layers_changed": len(kept),
         "change_kept": [round(min(share), 3), round(sum(share) / len(share), 3), round(max(share), 3)]}, indent=1))
    vace_weights.commit()
    print(f"change kept by the {len(kept)} merged layers: min {min(share):.2f}, mean {sum(share) / len(share):.2f}, "
          f"max {max(share):.2f}; {left // 2} low-rank pairs left for run time")
    size = sum(f.stat().st_size for f in Path(VACE_14B_FAST).rglob("*") if f.is_file())
    print(f"{VACE_14B_FAST}: {size / 1e9:.1f} GB in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------
# Reading the frames
# ---------------------------------------------------------------------------------------------------------------

@app.cls(image=leffa_image, gpu=["L4", "A10G"], memory=8192, timeout=600, volumes={"/ckpts": leffa_weights},
         max_containers=PARTS, scaledown_window=PREP_IDLE_S)
class Preparer:
    """Leffa's body-part model and pose finder, loaded once per machine. Several of these run at once, each on a
    share of the 81 frames."""

    @modal.enter()
    def load(self):
        import sys
        os.chdir("/leffa")
        sys.path.insert(0, "/leffa")
        from preprocess.humanparsing.run_parsing import Parsing
        from preprocess.openpose.run_openpose import OpenPose
        ck = "/ckpts"
        self.parsing = Parsing(atr_path=f"{ck}/humanparsing/parsing_atr.onnx", lip_path=f"{ck}/humanparsing/parsing_lip.onnx")
        self.openpose = OpenPose(body_model_path=f"{ck}/openpose/body_pose_model.pth")

    @modal.method()
    def boxes(self, frames: list) -> list:
        """For each frame (JPEG): the person's box (x0, y0, x1, y1) in the frame's own pixels, or None (as
        video_engine.py)."""
        import cv2
        import numpy as np
        from PIL import Image
        from leffa_utils.utils import resize_and_center
        out = []
        for data in frames:
            f = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            fh, fw = f.shape[:2]
            scale = min(384 / fw, 512 / fh)
            ox, oy = (384 - fw * scale) / 2, (512 - fh * scale) / 2
            photo = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            parse, _ = self.parsing(resize_and_center(photo, 768, 1024).resize((384, 512)))
            ys, xs = np.where(person_only(np.array(parse.resize((384, 512), Image.NEAREST))) != 0)
            out.append(((xs.min() - ox) / scale, (ys.min() - oy) / scale, (xs.max() - ox) / scale, (ys.max() - oy) / scale)
                       if len(ys) >= 500 else None)
        return out

    @modal.method()
    def read(self, frames: list, pose: bool = True) -> list:
        """For each 3:4 frame (PNG or JPEG): {"labels": its body-part labels as a PNG of the frame's size, "points":
        the 18 pose points [x, y] in the frame's pixels, None where not found (all None if no pose)}, or None if the
        frame could not be read at all."""
        import cv2
        import numpy as np
        from PIL import Image
        out = []
        for data in frames:
            f = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            fh, fw = f.shape[:2]
            small = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((384, 512))
            try:
                parse, _ = self.parsing(small)
                labels = person_only(np.array(parse.resize((fw, fh), Image.NEAREST)).astype(np.uint8))
            except Exception as e:             # filled in from a neighbouring frame by prepare()
                print(f"frame unreadable: {e!r}")
                out.append(None)
                continue
            points = [None] * 18
            if pose:
                try:
                    found = self.openpose(small)["pose_keypoints_2d"]
                    points = [[float(p[0]) * fw / 384, float(p[1]) * fh / 512] if (p[0] > 0 or p[1] > 0) else None
                              for p in list(found)[:18]]
                    points += [None] * (18 - len(points))
                except Exception as e:         # nobody found: no points, the labels still count
                    print(f"no pose: {e!r}")
            out.append({"labels": cv2.imencode(".png", labels)[1].tobytes(), "points": points})
        return out


def shares(items: list) -> list:
    """[items] cut into at most PARTS runs, for PARTS machines."""
    size = max(1, -(-len(items) // PARTS))
    return [items[k:k + size] for k in range(0, len(items), size)]


def black_edges(frames: list, dark: int = 24, most: float = 0.06) -> tuple:
    """(left, top, right, bottom): how many columns and rows at each edge of [frames] are black all through the video.
    A WhatsApp video has a black line down each side (2026-12-06): where the crop reached past the video's edge, the
    edge column was repeated, and that black line became black bars down both sides of the dressed video (tests 12
    and 13). The crop now repeats the first column inside the black instead. [dark]: brightest channel at most this
    (in 98 of 100 pixels of the column or row, over every 8th frame). A border wider than [most] of the frame is not
    a border (a dark room, whose columns would otherwise be replaced by the first lighter one): 0 for that edge."""
    import numpy as np

    stack = np.stack([f.max(axis=2) for f in frames[::8]]).max(axis=0)     # each pixel's brightest over the frames
    h, w = stack.shape
    cols = np.percentile(stack, 98, axis=0) <= dark
    rows = np.percentile(stack, 98, axis=1) <= dark

    def run(flags, limit):
        n = 0
        while n < len(flags) and flags[n]:
            n += 1
        return n if n <= limit else 0

    return (run(cols, w * most), run(rows, h * most), run(cols[::-1], w * most), run(rows[::-1], h * most))


@app.function(image=leffa_image, cpu=2.0, memory=8192, timeout=1200, volumes={"/r": runs})
def prepare(video: bytes, run: str) -> dict:
    """81 frames from the whole video, cropped round the person (one box for all of them, as video_engine.py), saved
    in the runs volume under <run>/: person_NNN.png (624 x 832), big_NNN.jpg (768 x 1024, the same crop), and each
    frame's body-part labels (labels_NNN.png) and pose points (points.json). Returns the frame rate that plays the
    81 frames over the video's own length."""
    import tempfile
    import cv2
    import numpy as np

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video)
    try:
        cap = cv2.VideoCapture(f.name)         # turns the frames upright from the video's rotation tag
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = 0
        while cap.grab():                      # counting without decoding: the header's count can be off
            count += 1
        cap.release()
        if count < 10:
            raise VideoProblem("The video could not be read.")
        seconds = count / fps
        if seconds > MAX_SECONDS:
            raise VideoProblem(f"The video is {seconds:.0f} seconds long. Choose one of 10 seconds or less.")
        wanted = np.linspace(0, count - 1, FRAMES).round().astype(int)
        need = set(wanted.tolist())
        cap = cv2.VideoCapture(f.name)
        picked = {}
        for i in range(count):
            if not cap.grab():
                break
            if i in need:
                ok, frame = cap.retrieve()
                if ok:
                    big = max(frame.shape[:2])
                    if big > LONGEST:
                        s_ = LONGEST / big
                        frame = cv2.resize(frame, (round(frame.shape[1] * s_), round(frame.shape[0] * s_)),
                                           interpolation=cv2.INTER_AREA)
                    picked[i] = frame
        cap.release()
    finally:
        os.unlink(f.name)
    if not picked:
        raise VideoProblem("The video could not be read.")
    keys = sorted(picked)
    clip = [picked.get(i, picked[min(keys, key=lambda k: abs(k - i))]) for i in wanted]

    jpegs = [cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for c in clip]
    found = [b for part in Preparer().boxes.map(shares(jpegs)) for b in part if b is not None]
    if len(found) < FRAMES // 2:
        raise VideoProblem("I could not find a person in most of the video. Stand where the camera sees all of you.")
    fh, fw = clip[0].shape[:2]
    # One box round the person as they usually are: frames where they are much taller (walking up to the phone
    # after starting it, 2026-12-05) are left out of it, so in the rest they are not small, and the box does not
    # reach past the video's edges. In those frames the person is cut by the box instead.
    tall = sorted(b[3] - b[1] for b in found)[len(found) // 2] * 1.25
    usual = [b for b in found if b[3] - b[1] <= tall]
    boxed = usual if len(usual) >= len(found) // 2 else found
    x0, y0 = min(b[0] for b in boxed), min(b[1] for b in boxed)
    x1, y1 = max(b[2] for b in boxed), max(b[3] for b in boxed)
    height = (y1 - y0) * 1.12
    width = max(height * 0.75, (x1 - x0) * 1.1)
    height = width / 0.75
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (int(cx - width / 2), int(cy - height / 2), int(cx + width / 2), int(cy + height / 2))
    left, top, right, bottom = black_edges(clip)            # a black border is left out (black_edges)
    ys_i = np.clip(np.arange(box[1], box[3]), top, fh - 1 - bottom)   # past the edge, the edge row/column repeats
    xs_i = np.clip(np.arange(box[0], box[2]), left, fw - 1 - right)
    crops = [c[ys_i][:, xs_i] for c in clip]
    pngs = [cv2.imencode(".png", cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA))[1].tobytes() for c in crops]
    bigs = [cv2.imencode(".jpg", cv2.resize(c, (BIG_W, BIG_H), interpolation=cv2.INTER_AREA if c.shape[0] >= BIG_H
                                            else cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            for c in crops]

    results = [r for part in Preparer().read.map(shares(pngs)) for r in part]
    good = [i for i, r in enumerate(results) if r is not None]
    if not good:
        raise VideoProblem("I could not read your body in the video. Stand where the camera sees all of you.")
    folder = Path(f"{RUNS_ROOT}/{run}")
    folder.mkdir(parents=True, exist_ok=True)
    points = []
    for i in range(FRAMES):
        r = results[i] if results[i] is not None else results[min(good, key=lambda g: abs(g - i))]   # a neighbour's
        (folder / f"person_{i:03d}.png").write_bytes(pngs[i])
        (folder / f"big_{i:03d}.jpg").write_bytes(bigs[i])
        (folder / f"labels_{i:03d}.png").write_bytes(r["labels"])
        points.append(r["points"])
    (folder / "points.json").write_text(json.dumps(points))
    runs.commit()
    return {"fps": FRAMES / seconds, "seconds": round(seconds, 1), "box": box, "frame": [fw, fh],
            "black_edges": [left, top, right, bottom]}


# ---------------------------------------------------------------------------------------------------------------
# Key frames and masks (plain numpy: checked on this computer by outfit_video_check.py)
# ---------------------------------------------------------------------------------------------------------------

def person_only(labels, reach: float = PERSON_REACH):
    """[labels] with only the person kept: the biggest connected area of labelled pixels, and every piece within
    [reach] of its height of it (a hand, a shoe or the hair parted from the rest by a thin gap). Anything further
    away goes back to the room. A wooden stand at the bottom of the user's video (2026-12-06) was read as shoes
    and legs, about 140 px below the feet: the crop grew to take it in, the mask reached onto it and VACE drew a
    third shoe there."""
    import cv2
    import numpy as np
    n, parts, stats, _ = cv2.connectedComponentsWithStats((labels != 0).astype(np.uint8), connectivity=8)
    if n <= 2:                                 # nothing labelled, or one piece
        return labels
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    r = max(3, int(round(reach * stats[main, cv2.CC_STAT_HEIGHT])))
    near = cv2.dilate((parts == main).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    kept = np.unique(parts[near & (parts > 0)])
    out = labels.copy()
    out[~np.isin(parts, kept)] = 0
    return out


def frame_facts(labels, points) -> dict:
    """What the key frame choice needs to know of one frame: how much of the head is face (about 0 from the back),
    how tall the person is (of the frame), whether all of them is in it (head to feet, not cut by an edge), and how
    far apart the shoulders are (of the person's height: square to the camera)."""
    import numpy as np
    points = points or [None] * 18
    face = int((labels == 11).sum())
    hair = int(np.isin(labels, (1, 2)).sum())
    body = (labels != 0) & (labels != BAG)
    rows = np.where(body.any(axis=1))[0]
    tall = int(rows.max() - rows.min()) if len(rows) else 0
    feet = (int(np.isin(labels, (9, 10)).sum()) > 0.0005 * labels.size
            or (points[10] is not None and points[13] is not None))
    whole = bool(feet and len(rows) and rows.min() > 2 and rows.max() < labels.shape[0] - 3)
    sh = points[2] is not None and points[5] is not None and tall > 0
    return {"facing": face / max(1, face + hair), "head": (face + hair) / labels.size,
            "height": tall / labels.shape[0], "whole": whole, "feet": bool(feet),
            "shoulders": abs(points[2][0] - points[5][0]) / tall if sh else 0.0, "body": float(body.mean())}


def stillness(labels: list) -> list:
    """How still each frame is: its body's overlap with the frames either side (1: nothing moved). A frame taken
    mid-stride is blurred, and FLUX.2 stood the person up straight in it (2026-12-05)."""
    import cv2
    import numpy as np
    small = [cv2.resize(((L != 0) & (L != BAG)).astype(np.uint8), (L.shape[1] // 4, L.shape[0] // 4),
                        interpolation=cv2.INTER_NEAREST) > 0 for L in labels]

    def overlap(a, b):
        union = (a | b).sum()
        return float((a & b).sum() / union) if union else 0.0
    out = []
    for i in range(len(small)):
        near = [small[j] for j in (i - 1, i + 1) if 0 <= j < len(small)]
        out.append(float(np.mean([overlap(small[i], n) for n in near])) if near else 0.0)
    return out


def pick_keys(facts: list, back: bool = True) -> dict:
    """{"front": the frame to dress first, "back": a frame of the back} (no "back" unless the person shows their
    back for at least 3 frames, at least 8 frames from the front one). A key frame faces the right way, shows all
    of the person at their usual size (not walking up to the phone), is still ("still" from stillness()), and has
    the shoulders square to the camera."""
    heights = sorted(f["height"] for f in facts if f["height"] > 0)
    usual = heights[len(heights) // 2] if heights else 0.0

    def good(f):
        return f["whole"] and usual > 0 and abs(f["height"] / usual - 1) < 0.2

    def score(f):
        return f.get("still", 0.0) + 0.5 * f["shoulders"]

    front = max(range(len(facts)), key=lambda i: (facts[i]["facing"] >= FRONT_FACING, good(facts[i]), score(facts[i])))
    keys = {"front": front}
    if back:
        backs = [i for i, f in enumerate(facts) if f["facing"] < BACK_FACING and f["head"] > 0.002 and f["body"] > 0.05]
        far = [i for i in backs if abs(i - front) >= 8]
        if len(backs) >= 3 and far:
            keys["back"] = max(far, key=lambda i: (good(facts[i]), score(facts[i])))
    return keys


def tight_box(labels, width: int, height: int):
    """The person in a key frame as the photo engine's Framer.frame frames a photo: their box with 12 % more height,
    widened to 3:4, in the pixels of a [width] x [height] picture of the same frame ([labels] may be another size).
    None if nobody is found."""
    import numpy as np
    ys, xs = np.where((labels != 0) & (labels != BAG))
    if len(ys) < 500:
        return None
    sx, sy = width / labels.shape[1], height / labels.shape[0]
    x0, x1, y0, y1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
    tall = (y1 - y0) * 1.12
    wide = max(tall * 0.75, (x1 - x0) * 1.1)
    tall = wide / 0.75
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (int(round(cx - wide / 2)), int(round(cy - tall / 2)), int(round(cx + wide / 2)), int(round(cy + tall / 2)))


def cut_box(picture, box, width: int, height: int):
    """[box] of [picture] (past its edges the edge row or column repeats, as Framer.frame), at [width] x [height]."""
    import cv2
    import numpy as np
    h, w = picture.shape[:2]
    ys = np.clip(np.arange(box[1], box[3]), 0, h - 1)
    xs = np.clip(np.arange(box[0], box[2]), 0, w - 1)
    part = picture[ys][:, xs]
    return cv2.resize(part, (width, height), interpolation=cv2.INTER_AREA if part.shape[0] >= height else cv2.INTER_CUBIC)


def put_box(picture, part, box):
    """[part] (a picture of [box] of [picture], any size) put back in a copy of [picture] where [box] is; the parts
    of the box past the picture's edges are left out."""
    import cv2
    out = picture.copy()
    h, w = picture.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    part = cv2.resize(part, (bw, bh), interpolation=cv2.INTER_AREA if part.shape[0] >= bh else cv2.INTER_CUBIC)
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = part[y0 - box[1]:y1 - box[1], x0 - box[0]:x1 - box[0]]
    return out


OLD_TOP = (4, 7, 17)                       # upper clothes, dress, scarf: the person's own top


def box_labels(labels, box, width: int, height: int):
    """[labels] (any size) of a frame cut as cut_box cuts [box] of the frame's [width] x [height] picture: the
    labels of the key frame FLUX.2 is given, pixel for pixel (nearest, so no label is blended)."""
    import cv2
    import numpy as np
    big = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
    if box is None:
        return big
    h, w = big.shape
    ys = np.clip(np.arange(box[1], box[3]), 0, h - 1)
    xs = np.clip(np.arange(box[0], box[2]), 0, w - 1)
    return cv2.resize(big[ys][:, xs], (width, height), interpolation=cv2.INTER_NEAREST)


def dark_plain(picture: bytes | None) -> bool:
    """The garment on [picture] (on white) is one even dark colour with no colour in it: black or near it, as
    colour_checked's black (no chroma, dark, and 90 % of it dark too, so no light print or stripe)."""
    m = picture_colour(picture) if picture else None
    return bool(m and m["chroma"] < NEUTRAL_CHROMA and m["lightness"] < BLACK_LIGHTNESS and m["light90"] < EVEN_DARK)


def plain_old_top(picture: bytes, labels) -> bytes:
    """The key frame [picture] (a JPEG; [labels] its body-part labels, the same size) with the person's own top made
    one flat colour, its median, for FLUX.2 only. 2026-12-07 (V1): over the wearer's printed tee (a big grey V on
    the chest, a band on the back), FLUX.2 left the print as lighter shading in a new plain black shirt, front and
    back, and VACE carried it through the whole video. Holes in the top (a logo the parser called something else)
    are filled; the face, hair, arms and hands and the room are left as they are."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    top = np.isin(labels, OLD_TOP)
    if img is None or top.sum() < 500 or img.shape[:2] != labels.shape:
        return picture
    closed = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    top = top | (closed & (labels != 0) & ~np.isin(labels, HEAD + ARMS))
    colour = np.median(img[top], axis=0).astype(np.float32)
    alpha = cv2.GaussianBlur(top.astype(np.float32), (0, 0), 1.5)[..., None]
    out = img.astype(np.float32) * (1 - alpha) + colour * alpha
    return cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


BUTTONED_CUFFS = re.compile(r"\bbuttoned cuffs?\b", re.IGNORECASE)
OLD_TOP_GONE = ", no long sleeves, no cuffs, no other collar."


def video_instruction(text: str, top: str | None) -> str:
    """FLUX.2's instruction (engine.flux2_instruction, shared with Photo Try-On and left as it is there) for the
    video's key frames, when the new top is a shirt with buttoned cuffs. 2026-12-07 (V1): the black button-down came
    out with wide cuffs flaring out like wings (the product's are plain barrel cuffs), beside an instruction saying
    "no long sleeves, no cuffs" (meant for the wearer's own top) about a shirt that has both. The cuffs are said as
    they must look. Other tops are told exactly what they were told before (their words stay read and cached)."""
    if not top or not BUTTONED_CUFFS.search(top):
        return text
    text = text.replace(OLD_TOP_GONE, ", no old sleeve, cuff or collar.")
    return text.replace(" Nothing is added that is not in the pictures",
                        " The shirt's cuffs are buttoned shut, snug round the wrists and no wider than the sleeves: "
                        "they do not flare out or fold back. Nothing is added that is not in the pictures", 1)


def key_match(before, after) -> dict:
    """How well FLUX.2's key frame lines up with the frame it was given (body-part labels of each, the same size):
    the overlap of the head, and of the whole body (new clothes may change the body's outline a little)."""
    import numpy as np

    def overlap(a, b):
        union = (a | b).sum()
        return round(float((a & b).sum() / union), 2) if union else 0.0
    body = lambda L: (L != 0) & (L != BAG)
    return {"head": overlap(np.isin(before, HEAD), np.isin(after, HEAD)), "body": overlap(body(before), body(after))}


def hand_zone(labels, points, start: float | None = None):
    """The hands: bare-arm pixels past each wrist (pose points), kept as they are, never redrawn. They start [start]
    forearm lengths past the wrist point (negative: before it, up the forearm)."""
    import numpy as np
    start = HAND_FROM if start is None else start
    h, w = labels.shape
    arms = np.isin(labels, ARMS)
    zone = np.zeros((h, w), bool)
    if not arms.any() or not points:
        return zone
    yy, xx = np.mgrid[0:h, 0:w]
    for elbow, wrist in ((3, 4), (6, 7)):
        pw, pe = points[wrist], points[elbow]
        if pw is None:
            continue
        wx, wy = pw
        if pe is not None:
            dx, dy = wx - pe[0], wy - pe[1]
            length = max(float(np.hypot(dx, dy)), 1.0)
        else:
            dx = dy = 0.0
            length = 0.12 * h
        r = max(0.6 * length, 0.03 * h)
        cx, cy = wx + 0.3 * dx, wy + 0.3 * dy
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        if pe is not None:                     # from the wrist outwards, not up the forearm
            disk &= ((xx - wx) * dx + (yy - wy) * dy) >= start * length * length
        zone |= disk
    return zone & arms


def hand_room(labels, points, cuff: int = CUFF_PX, cuff_room: float | None = None):
    """The room round each kept hand (hand_zone), from where the hand starts outward: never redrawn. With it in the
    mask, VACE carried the new long sleeve on past the cuff, as a flap hanging beside the hand (2026-12-06: the
    wearer had short sleeves, so nothing showed where a sleeve stops). Only room that is nearer the hand than the
    rest of the body counts, so room beside the legs and torso stays free for looser clothes; [cuff] px past the
    hand's start stay free, for a cuff a little wider than the wrist, or [cuff_room] forearm lengths past the wrist
    point if that is more (a cuff that covers the wrist). Nothing without an elbow point to tell which way the arm
    goes."""
    import cv2
    import numpy as np
    cuff_room = CUFF_ROOM if cuff_room is None else cuff_room
    h, w = labels.shape
    out = np.zeros((h, w), bool)
    hands = hand_zone(labels, points, start=ROOM_FROM)     # which room is the hand's: as in test10, the cuff aside
    rings = np.zeros((h, w), bool)
    past = np.zeros((h, w), bool)
    if not hands.any():
        return out
    rest = (labels != 0) & ~hands
    to_hand = cv2.distanceTransform((~hands).astype(np.uint8), cv2.DIST_L2, 5)
    to_rest = cv2.distanceTransform((~rest).astype(np.uint8), cv2.DIST_L2, 5) if rest.any() else np.full((h, w), 1e9)
    near = (labels == 0) & (to_hand < to_rest)
    yy, xx = np.mgrid[0:h, 0:w]
    for elbow, wrist in ((3, 4), (6, 7)):
        pw, pe = points[wrist], points[elbow]
        if pw is None or pe is None:
            continue
        wx, wy = pw
        dx, dy = wx - pe[0], wy - pe[1]
        length = max(float(np.hypot(dx, dy)), 1.0)
        along = ((xx - wx) * dx + (yy - wy) * dy) / length          # px past the wrist, along the forearm
        reach = max(2.5 * length, 0.15 * h)       # the whole patch of room the hand owns (1.2 left hooks below it)
        to_wrist = (xx - wx) ** 2 + (yy - wy) ** 2
        start = ROOM_FROM * length + cuff                            # px past the wrist where the room is locked
        free = HAND_FROM * length + max(cuff, cuff_room * length)   # but up to here, close round the wrist, a cuff
        rings |= (along >= start) & (along < free) & (to_wrist <= max(CUFF_REACH * length, 0.04 * h) ** 2)
        out |= (along >= start) & (to_wrist <= reach * reach)
        past |= (along >= free) & (to_wrist <= reach * reach)
    # After both hands: one hand's room never locks the other's cuff, and a cuff never frees room past either wrist's
    # cuff (side on, the far wrist's point can sit on the near hand, 2026-12-06 frame 41).
    return out & near & ~(rings & ~past)


def change_mask(labels, points, margin: int = MARGIN):
    """Where a frame may change: the body less the head and hands (the clothes, neck, arms, legs and feet), grown
    by [margin] px for looser clothes; beside the head only the body itself, never the room; never a bag. The
    head's edge (a pixel) may change, so the old collar goes (as video_engine.py)."""
    import cv2
    import numpy as np
    head = np.isin(labels, HEAD)
    body = (labels != 0) & (labels != BAG)
    hands = hand_zone(labels, points)
    change = body & ~head & ~hands
    if not change.any():
        return change
    k = 2 * margin + 1
    grown = cv2.dilate(change.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    rows = np.where(head.any(axis=1))[0]
    if len(rows):
        chin = rows.max()
        grown[:chin + 1] &= body[:chin + 1]
        near = cv2.dilate(head.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        grown &= ~(near & ~body)
    head_core = cv2.erode(head.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return grown & ~head_core & ~hands & (labels != BAG) & ~hand_room(labels, points)


def body_shape(points, height: int, shape) -> "np.ndarray":
    """A loose body drawn from the pose points alone: the torso (shoulders to hips) and the arms and legs as thick
    strokes, wide enough for any usual top or trousers, whatever the person wears now."""
    import cv2
    import numpy as np
    out = np.zeros(shape, np.uint8)
    if not points:
        return out > 0

    def at(k):
        p = points[k] if k < len(points) else None
        return (int(round(p[0])), int(round(p[1]))) if p is not None else None
    arm, leg = max(3, int(0.07 * height)), max(3, int(0.10 * height))
    torso = [at(k) for k in (2, 5, 11, 8)]          # right shoulder, left shoulder, left hip, right hip
    if all(torso):
        cv2.fillConvexPoly(out, np.array(torso, np.int32), 1)
        cv2.polylines(out, [np.array(torso, np.int32)], True, 1, thickness=arm)
    for a, b, width in ((2, 3, arm), (3, 4, arm), (5, 6, arm), (6, 7, arm),
                        (8, 9, leg), (9, 10, leg), (11, 12, leg), (12, 13, leg)):
        pa, pb = at(a), at(b)
        if pa and pb:
            cv2.line(out, pa, pb, 1, thickness=width)
    return out > 0


def envelope_mask(labels, points, margin: int = ENVELOPE_MARGIN, reach: float = ENVELOPE_REACH):
    """Where a frame may change, as a loose rounded shape that does not show the old clothes' outline (2026-12-05: with
    change_mask, a baggy tee's outline made VACE give the new top a side slit and a long back flap). It covers the
    body less the head and hands, the old clothes, and a loose body from the pose (body_shape); grown [margin] px all
    round; each side edge then reaches the widest point within [reach] of the person's height above and below it, so
    where the old hem, slit or flap was cannot be seen. Not past the body's top and bottom (plus [margin]). The same
    rules as change_mask: beside the head only the body itself, never the room; never a bag; the hands kept."""
    import cv2
    import numpy as np
    head = np.isin(labels, HEAD)
    body = (labels != 0) & (labels != BAG)
    hands = hand_zone(labels, points)
    change = body & ~head & ~hands
    if not change.any():
        return change
    rows = np.where(body.any(axis=1))[0]
    height = int(rows.max() - rows.min()) + 1
    region = change | (body_shape(points, height, labels.shape) & ~head)
    k = 2 * margin + 1
    grown = cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    v = max(1, int(reach * height))
    grown = cv2.dilate(grown, np.ones((2 * v + 1, 1), np.uint8))
    used = np.where(change.any(axis=1))[0]
    grown[:max(0, used.min() - margin)] = 0
    grown[used.max() + margin + 1:] = 0
    filled = grown.copy()                              # holes inside (between an arm and the body) filled
    flood = np.zeros((filled.shape[0] + 2, filled.shape[1] + 2), np.uint8)
    cv2.floodFill(filled, flood, (0, 0), 2)
    grown = (grown > 0) | (filled == 0)
    grown = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 6) > 0.5
    head_rows = np.where(head.any(axis=1))[0]
    if len(head_rows):
        chin = head_rows.max()
        grown[:chin + 1] &= body[:chin + 1]
        near = cv2.dilate(head.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        grown &= ~(near & ~body)
    head_core = cv2.erode(head.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return grown & ~head_core & ~hands & (labels != BAG) & ~hand_room(labels, points)


PLATE_STEP = 2                             # every 2nd frame makes the room plate (41 of 81: enough, half the time)
PLATE_FRAMES = 6                           # of those, frames a pixel must be clear room in to know the room there
PLATE_CLEAR = 12                           # px from the person (and anything not room) for a pixel to be clear room
STATIC_ROOM = 8.0                          # 0-255: clear room this close to the plate (most frames): the camera stood
NOT_ROOM = 40                              # 0-255: a pixel called room this far from the plate is not room
TRIM_BELOW = 100                           # px below the chin to which room beside the shoulders is checked
TRIM_REACH = 25                            # px from the body within which such room is checked
HEAD_SPARE = 8                             # px round the head (its label is coarse) where nothing is checked
ARM_SPARE = 15                             # and round the bare arms and hands (a fast hand is blurred into the room)
FACE_REACH = 25                            # px round the head where a beard and VACE's light patches are put back
PATCH_LIGHTER = 25                         # 0-255: how much lighter than the frame VACE's output is in such a patch


def room_plate(frames: list, labels: list):
    """The room with nobody in it, when the camera stood still (the phone on a stand): each pixel's median over the
    frames (every PLATE_STEP-th) where it is clear room, NaN where it was not clear room in PLATE_FRAMES of them. None
    when the camera moved: most frames' clear room then differs from the plate by more than STATIC_ROOM. Float32
    H x W x 3, RGB as [frames]."""
    import cv2
    import numpy as np
    picks = list(range(0, len(frames), PLATE_STEP))
    k = 2 * PLATE_CLEAR + 1
    clear = np.stack([cv2.erode((labels[i] == 0).astype(np.uint8), np.ones((k, k), np.uint8)) > 0 for i in picks])
    enough = clear.sum(0) >= PLATE_FRAMES
    if enough.mean() < 0.2:
        return None
    plate = np.full(frames[0].shape, np.nan, np.float32)
    for c in range(3):
        stack = np.stack([frames[i][..., c] for i in picks]).astype(np.float32)
        stack[~clear] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                plate[..., c] = np.where(enough, np.nanmedian(stack, axis=0), np.nan)
    off = []
    for n, i in enumerate(picks):
        on = clear[n] & enough
        if on.sum() > 2000:
            off.append(float(np.median(np.abs(frames[i][on].astype(np.float32) - plate[on]).max(-1))))
    if not off or float(np.percentile(off, 80)) > STATIC_ROOM:
        return None
    return plate


def composite(orig, gen, mask, old_labels, new_labels, plate=None):
    """The frame [orig] with VACE's [gen] (same size) laid on where the body is, old or new, inside [mask]: the room
    inside the mask stays the frame's own. VACE's light is first matched to the frame's on a ring round the mask.
    Two mends (2026-12-07, V1; the parser's labels at the head are coarse):
    - Close round the head (FACE_REACH), the frame's own pixels stay on a beard (dark and colourless, called face or
      neck by the parser), and where VACE's output is colourless and much lighter than the frame (PATCH_LIGHTER) on
      the face or hair: VACE had redrawn the lower beard (called neck, so inside the mask) grey and hazy, and left
      grey patches on the beard and cheek.
    - [plate] (room_plate: the camera stood still): beside the shoulders (from the head's middle to TRIM_BELOW below
      the chin, within TRIM_REACH of the body), a pixel called room that is not the room (NOT_ROOM from the plate)
      and is not dark and colourless like hair or a beard becomes the room from the plate: red trim of the wearer's
      old tee, called room, stayed at the shoulder as they turned (the mask leaves the room beside the head alone)."""
    import cv2
    import numpy as np
    raw = gen.astype(np.int16)
    gen = gen.astype(np.float32)
    body_old = (old_labels != 0) & (old_labels != BAG)
    body = body_old | ((new_labels != 0) & (new_labels != BAG))
    take = cv2.dilate((mask & body).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    take &= mask
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~mask
    if ring.sum() > 500:
        shift = np.clip(orig[ring].astype(np.float32).mean(0) - gen[ring].mean(0), -12, 12)
        gen = gen + shift
    alpha = np.minimum(cv2.GaussianBlur(take.astype(np.float32), (0, 0), 1.5),
                       cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0))[..., None]
    out = gen * alpha + orig.astype(np.float32) * (1 - alpha)
    head = np.isin(old_labels, HEAD)
    if not head.any():
        return np.clip(out, 0, 255).astype(np.uint8)
    head8 = head.astype(np.uint8)
    lab = cv2.cvtColor(orig, cv2.COLOR_RGB2LAB).astype(np.float32)
    hairlike = (lab[..., 0] < 0.45 * 255) & (np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 15)
    f = 2 * FACE_REACH + 1
    near = cv2.dilate(head8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (f, f))) > 0
    colourless = (raw.max(-1) - raw.min(-1)) < 16
    lighter = raw.mean(-1) > orig.astype(np.float32).mean(-1) + PATCH_LIGHTER
    beard = (head | (old_labels == NECK)) & hairlike           # a beard, called face or neck by the parser
    own = take & near & (beard | (colourless & lighter & (head | hairlike)))
    if own.any():
        own = (cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & take & near & (head | hairlike)
        beta = np.maximum(cv2.GaussianBlur(own.astype(np.float32), (0, 0), 1.0), own * 0.9)[..., None]
        out = orig.astype(np.float32) * beta + out * (1 - beta)
    if plate is not None:
        rows = np.where(head.any(axis=1))[0]
        mid, chin = int((rows.min() + rows.max()) // 2), int(rows.max())
        band = np.zeros(head.shape, bool)
        band[mid:chin + TRIM_BELOW + 1] = True
        t, sp = 2 * TRIM_REACH + 1, 2 * HEAD_SPARE + 1
        zone = band & (old_labels == 0) & ~take & ~hairlike
        zone &= cv2.dilate(body_old.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))) > 0
        zone &= ~(cv2.dilate(head8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sp, sp))) > 0)
        arms = np.isin(old_labels, ARMS).astype(np.uint8)
        if arms.any():
            a = 2 * ARM_SPARE + 1
            zone &= ~(cv2.dilate(arms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a, a))) > 0)
        known = np.isfinite(plate[..., 0])
        clear = known & (old_labels == 0) & ~zone
        if zone.any() and clear.sum() > 2000:
            room = np.nan_to_num(plate) + np.median(orig[clear].astype(np.float32) - plate[clear], axis=0)
            odd = zone & known & (np.abs(orig.astype(np.float32) - room).max(-1) > NOT_ROOM)
            if odd.any():
                odd = (cv2.dilate(odd.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & zone & known
                beta = np.maximum(cv2.GaussianBlur(odd.astype(np.float32), (0, 0), 1.0), odd * 0.85)[..., None]
                out = room * beta + out * (1 - beta)
    return np.clip(out, 0, 255).astype(np.uint8)


def cuff_words(top: str | None) -> str:
    """How a long sleeve's cuff sits, for VACE, when the top's words give it cuffs at the wrists. 2026-12-06 (test11):
    told only "ribbed teal cuffs at the wrists", VACE drew thick turned-back cuffs that looked rolled up; FLUX.2 drew
    them flat. The fast VACE has no negative prompt (no CFG), so the flat cuff is said, and "rolled" never is (naming
    it can bring it). Short sleeves with cuffs (polos) get nothing: their cuffs are not at the wrists."""
    text = (top or "").lower()
    if "cuff" not in text or "short-sleeve" in text or "short sleeve" in text:
        return ""
    if not ("long-sleeve" in text or "long sleeve" in text or "reach the wrist" in text or "at the wrist" in text):
        return ""
    knit = "ribbed knit " if "rib" in text else ""
    return (f"The long sleeves end at the wrists in narrow, flat, close-fitting {knit}cuffs that lie smooth and flush "
            "with the wrists. ")


def vace_prompt(words: dict) -> str:
    """What VACE is told: the outfit in the same words FLUX.2 got (the catalogue's or the engine's own), and how a
    long sleeve's cuff sits (cuff_words)."""
    parts = [w for w in (words.get("top"), words.get("bottom"), words.get("shoe")) if w]
    outfit = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1] if parts else "new clothes"
    return (f"A person wearing {outfit}. {cuff_words(words.get('top'))}The same person, face, hair, hands, room and "
            "light as in the video, moving naturally. The clothes keep their exact colours, patterns and details in "
            "every frame. Realistic video.")


# ---------------------------------------------------------------------------------------------------------------
# VACE
# ---------------------------------------------------------------------------------------------------------------

@app.cls(image=vace_image, gpu="H100", memory=65536, timeout=2400, volumes={"/vace": vace_weights, "/r": runs},
         scaledown_window=VACE_IDLE_S, max_containers=1)
class VaceDresser:
    """Wan2.1-VACE on an H100: "14b" (bfloat16, about 33 GB), "14b-fast" (the same with the lightx2v speed add-on:
    a few steps, no CFG; see make_fast_weights) or "1.3b" (a cheap check that everything connects)."""
    size: str = modal.parameter(default="14b")

    @modal.enter()
    def load(self):
        import torch
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel
        torch.backends.cuda.matmul.allow_tf32 = True
        t0 = time.time()
        if self.size == "1.3b":
            root = VACE_1B
        elif self.size == "14b-fast":
            root = VACE_14B_FAST
            if not os.path.exists(f"{VACE_14B_FAST}/merged.json"):
                raise RuntimeError("the fast copy is not ready: run make_fast_weights first")
        else:
            root = VACE_14B_HALF if os.path.exists(f"{VACE_14B_HALF}/transformer/config.json") else VACE_14B
        transformer = WanVACETransformer3DModel.from_pretrained(root, subfolder="transformer", torch_dtype=torch.bfloat16)
        vae = AutoencoderKLWan.from_pretrained(VACE_14B, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanVACEPipeline.from_pretrained(VACE_14B, transformer=transformer, vae=vae, torch_dtype=torch.bfloat16)
        if self.size == "14b-fast":
            from diffusers import FlowMatchEulerDiscreteScheduler
            self.pipe.scheduler = lightx2v_scheduler(FlowMatchEulerDiscreteScheduler)
        else:
            self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=FLOW_SHIFT)
        self.pipe.to("cuda")
        if self.size == "14b-fast":
            made = json.loads(Path(f"{VACE_14B_FAST}/merged.json").read_text())
            if not made["pairs_merged"]:
                from safetensors.torch import load_file
                pairs = attach_lightx2v(self.pipe.transformer, load_file(f"/vace/lora/{LIGHTX2V[1]}"), made["strength"])
                print(f"speed add-on: {pairs} low-rank pairs added at run time")
        self.gpu = torch.cuda.get_device_name(0)
        self.load_seconds = round(time.time() - t0, 1)
        print(f"VACE {self.size} loaded from {root} in {self.load_seconds} s")

    @modal.method()
    def warm(self) -> str:
        return self.gpu

    @modal.method()
    def dress(self, run: str, prompt: str, refs: list, steps: int = STEPS) -> dict:
        """Fills the masked parts of <run>/vace_in_NNN.png (grey there; masks vace_mask_NNN.png, white: draw) and
        saves gen_NNN.png. [refs]: the garment pictures (on white), or none."""
        import numpy as np
        import torch
        from PIL import Image
        runs.reload()
        folder = Path(f"{RUNS_ROOT}/{run}")
        frames = [Image.open(folder / f"vace_in_{i:03d}.png").convert("RGB") for i in range(FRAMES)]
        masks = [Image.open(folder / f"vace_mask_{i:03d}.png").convert("L") for i in range(FRAMES)]
        references = [Image.open(io.BytesIO(r)).convert("RGB") for r in refs] or None
        t0 = time.time()
        with torch.no_grad():
            out = self.pipe(video=frames, mask=masks, reference_images=references, prompt=prompt,
                            negative_prompt=NEGATIVE, height=GEN_H, width=GEN_W, num_frames=FRAMES,
                            num_inference_steps=steps, guidance_scale=1.0 if self.size == "14b-fast" else GUIDANCE,
                            conditioning_scale=1.0,
                            generator=torch.Generator("cuda").manual_seed(SEED), output_type="np").frames[0]
        seconds = round(time.time() - t0, 1)
        print(f"VACE {self.size}: {FRAMES} frames, {steps} steps in {seconds} s")
        for i, frame in enumerate(out[:FRAMES]):
            Image.fromarray((np.clip(frame, 0, 1) * 255).round().astype(np.uint8)).save(folder / f"gen_{i:03d}.png")
        runs.commit()
        return {"gpu": self.gpu, "seconds": seconds, "load_seconds": self.load_seconds, "frames": len(out)}


# ---------------------------------------------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------------------------------------------

def flux_class():
    """The photo engine's FluxDresser, shutting down FLUX_IDLE_S after its work (its own setting keeps it 120 s)."""
    cls = modal.Cls.from_name(PHOTO_ENGINE, "FluxDresser")
    return cls.with_options(scaledown_window=FLUX_IDLE_S) if hasattr(cls, "with_options") else cls


def prompt_cached(text: str) -> bool:
    """Whether FLUX.2's input for [text] is kept on the flux2 volume (flux2_prompt's file), so the reader need not
    start for it. False where the volume is not mounted."""
    import hashlib
    return os.path.exists(f"{FLUX2_ROOT}/prompts/{hashlib.sha256(text.encode()).hexdigest()[:40]}.pt")


def reader_needed(garments: dict, tucked: str) -> bool:
    """Whether this outfit needs FLUX.2's 48 GB text reader (the photo engine's PromptReader: an H100 for about
    80-100 s and $0.2): a garment never described (flux2_describe_pair's file) or the front instruction never read
    (flux2_prompt's). Looked up on the flux2 volume, mounted on the job. True when it cannot tell."""
    import hashlib
    try:
        import engine
        if tucked not in ("yes", "no") or any(not g.get("cut") for g in garments.values()):
            return True
        flux2_vol.reload()
        words = {}
        for kind, g in garments.items():
            front = engine.on_white(g["front"])
            back = engine.on_white(g["back"]) if g.get("back") else None
            described = {}
            if not g.get("words") or back:
                key = hashlib.sha256(front + b"|" + (back or b"")).hexdigest()[:40]
                path = Path(f"{FLUX2_ROOT}/describe/{key}_{kind}_v{engine.DESCRIBE_VERSION}.json")
                if not path.exists():
                    return True
                described = json.loads(path.read_text(encoding="utf-8"))
            words[kind] = g.get("words") or colour_checked(described.get("front"), front)
        top, bottom = "top" in garments, "bottom" in garments
        outfit = bool(engine.FLUX2_OUTFIT and top and bottom and tucked == "no")
        text = engine.flux2_instruction(words, top, bottom, "shoe" in garments, tucked == "yes", back=False,
                                        outfit=outfit)
        return not prompt_cached(video_instruction(text, words.get("top")))
    except Exception:
        print(f"could not tell if the text reader is needed (taken as needed):\n{traceback.format_exc()[-400:]}")
        return True


def picture_colour(picture: bytes) -> dict | None:
    """A garment's own colour, measured on its picture (on white): the median lightness L* (0-100) and chroma of the
    pixels that are not the white background, and the L* that 90 % of them stay under. None if too little is found."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    light = lab[..., 0] * 100 / 255
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    on = ~((light > 93) & (chroma < 6))
    if on.mean() < 0.05:
        return None
    return {"lightness": float(np.median(light[on])), "chroma": float(np.median(chroma[on])),
            "light90": float(np.percentile(light[on], 90))}


GREYS = re.compile(r"\b(?:(?:very|mid|medium|dark|deep|light|pale)[- ])*(?:grey|gray|charcoal)(?:[- ](?:grey|gray))?\b",
                   re.IGNORECASE)
FADING = re.compile(r",?\s*\b(?:(?:slightly|lightly|heavily|a little)\s+)?(?:faded|washed[- ]out|stone-?washed|"
                    r"acid[- ]washed)\b", re.IGNORECASE)


def colour_checked(words: str | None, picture: bytes | None) -> str | None:
    """The reader's words for a garment, its own colour checked on [picture]: a black garment it called grey or
    charcoal (and faded) is called black. Only the garment's own colour (before " with ...") is looked at, never
    its details; a garment with colour in it (navy, olive, brown), or one the words already call black, is left as
    said."""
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


def outfit_text(garments: dict, log, tucked: str = "auto", picture: bytes | None = None,
                sides=("front", "back"), read=("front", "back")) -> dict:
    """The words half of dressing the key frames (dress_key_frames), which needs no key frame unless [tucked] is
    "auto" (then [picture], the front key frame, is asked how the top is worn): the clothes cut out and described,
    how the top is worn, the outfit pictures and each side's instruction, read into FLUX.2's input for the sides in
    [read] and any other already kept (the rest are read as they are dressed). So it can run while the video is
    read. Returns {"cut", "words", "tucked", "outfit", "instructions", "embeds"}."""
    import engine                               # engine.py, sent with this app (work_image)
    Framer = modal.Cls.from_name(PHOTO_ENGINE, "Framer")
    describe_pair = modal.Function.from_name(PHOTO_ENGINE, "flux2_describe_pair")
    tucked_of = modal.Function.from_name(PHOTO_ENGINE, "flux2_tucked")
    read_prompt = modal.Function.from_name(PHOTO_ENGINE, "flux2_prompt")
    framer = Framer()
    kinds = [k for k in ("top", "bottom", "shoe") if k in garments]

    log("preparing the clothes")
    cut = {}
    for kind in kinds:
        g = garments[kind]
        cut[kind] = {face: engine.on_white(pic) if g.get("cut") else engine.on_white(framer.garment.remote(pic, kind))
                     for face, pic in (("front", g["front"]), ("back", g.get("back"))) if pic}

    log("reading the clothes")
    said = {"front": {}, "back": {}}
    for kind in kinds:
        given = garments[kind].get("words")
        described = {}
        if not given or cut[kind].get("back"):
            try:
                described = describe_pair.remote(cut[kind]["front"], cut[kind].get("back"), kind) or {}
            except Exception:
                log(f"describing the {kind} failed:\n{traceback.format_exc()[-600:]}")
            checked = {side: colour_checked(text, cut[kind].get(side) or cut[kind]["front"])
                       for side, text in described.items()}
            for side in checked:
                if checked[side] != described[side]:
                    log(f"the {kind}'s colour ({side}) corrected from its picture: {checked[side][:90]}")
            described = checked
        front = given or described.get("front")
        said["front"][kind] = front
        said["back"][kind] = (described.get("back") if cut[kind].get("back") else None) or front

    choice, worn = tucked, None
    if "top" in garments and choice in ("yes", "no"):
        worn = choice == "yes"
        log(f"the top is worn {'tucked in' if worn else 'out'}: the user's choice")
    elif "top" in garments:
        log("looking at how the top is worn")
        try:
            worn = tucked_of.remote(picture)
        except Exception:
            log(f"telling tucked or not failed:\n{traceback.format_exc()[-600:]}")

    outfit = {}
    if engine.FLUX2_OUTFIT and "top" in garments and "bottom" in garments and not worn:
        log("laying out the outfit")
        for side in sides:
            tf = side if side in cut["top"] else "front"
            raw = garments["top"].get("back" if tf == "back" else "front") if garments["top"].get("cut") else None
            try:
                outfit[side] = framer.outfit.remote(raw or cut["top"][tf], cut["bottom"].get(side) or cut["bottom"]["front"])
            except Exception:
                log(f"the outfit picture failed:\n{traceback.format_exc()[-600:]}")
                outfit = {}
                break

    log("reading the instruction")
    instructions, embeds = {}, {}
    for side in sides:
        text = engine.flux2_instruction(said[side], "top" in garments, "bottom" in garments, "shoe" in garments,
                                        worn, back=side == "back", outfit=side in outfit)
        text = video_instruction(text, said["front"].get("top"))
        instructions[side] = text
        if side in read or prompt_cached(text):
            embeds[side] = read_prompt.remote(text)
    return {"cut": cut, "words": said, "tucked": worn, "outfit": outfit, "instructions": instructions,
            "embeds": embeds}


def dress_key_frames(pictures: dict, garments: dict, log, tucked: str = "auto", flux=None, on_dress=None,
                     text: dict | None = None, on_dressed=None, labels: dict | None = None) -> dict:
    """The key frames dressed as the photo engine dresses a view (its run_job, FLUX.2 path), with its own deployed
    pieces. [pictures]: {"front" | "back": the key frame, a 768 x 1024 JPEG}. [garments]: {"top" | "bottom" | "shoe":
    {"front": bytes, "back": bytes or None, "cut": already cut out, "words": the catalogue's line or None}}.
    [tucked]: "yes" / "no", the user's choice of how the new top is worn (2026-12-06: no 48 GB reader is loaded to
    tell), or "auto": as the person wears their own, asked of the reader (flux2_tucked, as Photo Try-On does).
    [flux]: the FluxDresser class to use (flux_class()); [on_dress]: called as FLUX.2 starts dressing.
    [text]: outfit_text's result when it was made earlier (while the video was read), else it is made here.
    [on_dressed]: called with how many key frames FLUX.2 is still dressing, as each one comes back.
    [labels]: {side: the key frame's body-part labels, its size}: when the new top is plain and dark (dark_plain),
    FLUX.2 is given the key frame with the person's own top made one flat colour (plain_old_top); keep() still
    takes the face, hair and room from the key frame as it is.
    Returns {"words": {side: {kind: words}}, "instructions", "tucked", "files": {name: bytes}, side: kept picture}."""
    Framer = modal.Cls.from_name(PHOTO_ENGINE, "Framer")
    FluxDresser = flux or flux_class()
    read_prompt = modal.Function.from_name(PHOTO_ENGINE, "flux2_prompt")
    framer = Framer()
    kinds = [k for k in ("top", "bottom", "shoe") if k in garments]
    sides = [s for s in ("front", "back") if s in pictures]
    if text is None:
        text = outfit_text(garments, log, tucked, pictures.get("front"), sides, sides)
    cut, outfit, embeds = text["cut"], text["outfit"], dict(text["embeds"])
    out = {"files": {f"outfit_{side}.png": picture for side, picture in outfit.items() if side in sides},
           "words": text["words"], "tucked": text["tucked"],
           "instructions": {side: text["instructions"][side] for side in sides}}
    for side in sides:
        if side not in embeds:                  # not read with the rest (it was not known to be wanted)
            log(f"reading the {side} instruction")
            embeds[side] = read_prompt.remote(out["instructions"][side])

    flat = {}
    if labels and "top" in cut and dark_plain(cut["top"].get("front")):
        for side in sides:
            if side in labels:
                flat[side] = plain_old_top(pictures[side], labels[side])
                out["files"][f"key_{side}_flat.jpg"] = flat[side]
        log(f"the person's own top made one flat colour for FLUX.2 (a plain dark new top): {sorted(flat)}")

    log("dressing the key frames")
    done, errors = {}, {}
    if on_dress:
        on_dress()
    left, lock = [len(sides)], threading.Lock()

    def came_back():
        with lock:
            left[0] -= 1
            n = left[0]
        if on_dressed:
            try:
                on_dressed(n)
            except Exception:
                log(f"starting the next machines failed:\n{traceback.format_exc()[-400:]}")

    def one(side):
        try:
            photo = pictures[side]
            items = [cut[k].get(side) or cut[k]["front"] for k in kinds]
            if side in outfit:                 # the top and trousers as one picture, then the shoes
                items = [outfit[side]] + items[2:]
            try:
                raw = FluxDresser().dress.remote(flat.get(side, photo), items, embeds[side])
            finally:
                came_back()
            kept = framer.keep.remote(photo, raw, [(cut[k]["front"], k) for k in kinds])
            done[side] = (raw, kept)
        except Exception:
            errors[side] = traceback.format_exc()[-900:]

    threads = [threading.Thread(target=one, args=(s,)) for s in sides]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if "front" not in done:
        raise RuntimeError(f"FLUX.2 could not dress the front key frame:\n{errors.get('front')}")
    for side, (raw, kept) in done.items():
        out["files"][f"key_{side}_photo.jpg"] = pictures[side]
        out["files"][f"key_{side}_raw.jpg"] = raw
        out["files"][f"key_{side}.jpg"] = kept
        out[side] = kept
    for side, error in errors.items():
        log(f"the {side} key frame was not dressed, and is left out:\n{error}")
    out["refs"] = [cut[k]["front"] for k in kinds]
    return out


def video_seconds(video: bytes) -> float | None:
    """The video's length, counted on the job's CPU before any GPU starts (as prepare counts it); None when it cannot
    be read."""
    import tempfile

    import cv2
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video)
    try:
        cap = cv2.VideoCapture(f.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = 0
        while cap.grab():
            count += 1
        cap.release()
    finally:
        os.unlink(f.name)
    return count / fps if count >= 10 else None


def warm_up(kind: str, size: str = "14b", flux=None):
    """Starts a machine loading now, without waiting for it: "flux" (FLUX.2, the photo engine's), "framer" (the
    photo engine's CPU helper that lays out the outfit and puts the face back) or "vace"."""
    try:
        if kind == "flux":
            (flux or flux_class())().warm.spawn()
        elif kind == "framer":
            modal.Cls.from_name(PHOTO_ENGINE, "Framer")().warm.spawn()
        else:
            VaceDresser(size=size).warm.spawn()
    except Exception:
        print(f"starting {kind} early failed (it starts when needed instead):\n{traceback.format_exc()[-400:]}")


def hold_preparers(n: int):
    """[n] frame readers (L4s) kept running and loaded until let go (0), so that a read finds them ready."""
    try:
        Preparer().update_autoscaler(min_containers=n)
    except Exception:
        print(f"keeping {n} L4s ready failed:\n{traceback.format_exc()[-400:]}")


class Ahead:
    """Machines started before they are needed, so their loading hides behind other work, and let go soon after:
    FLUX.2 (one machine per key frame), VACE when the key frames are dressed, the L4s just before their reads; and
    work started in the background (the outfit's words while the video is read). stop() lets everything go."""

    def __init__(self):
        self.at, self.timers, self.held, self._flux, self.fluxes = {}, [], 0, None, 0
        self.lock = threading.Lock()
        self.check_timer = self.reparse_timer = None

    def background(self, fn, *args):
        """[fn](*args) on a thread of its own; returns a Future (its result(), or its error, when wanted)."""
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(fn, *args)
        pool.shutdown(wait=False)
        return future

    def warm_flux(self, n: int = 1):
        """FLUX.2 machines started so far brought up to [n] (one per key frame: they dress at once). The first
        is at["flux"], the second at["flux_2"]."""
        with self.lock:
            new = list(range(self.fluxes, n))
            self.fluxes = max(self.fluxes, n)
            for k in new:
                self.at["flux" if k == 0 else f"flux_{k + 1}"] = time.time()
        for _ in new:
            warm_up("flux", flux=self.flux())

    def flux(self):
        """One FluxDresser class (flux_class()) for the early start and the dressing, so both reach one machine."""
        if self._flux is None:
            try:
                self._flux = flux_class()
            except Exception:
                print(f"FLUX.2 could not be looked up early:\n{traceback.format_exc()[-400:]}")
        return self._flux

    def warm(self, kind: str, size: str = "14b"):
        if kind == "flux":
            return self.warm_flux(1)
        with self.lock:
            if kind in self.at:
                return
            self.at[kind] = time.time()
        warm_up(kind, size)

    def later(self, seconds: float, fn, *args):
        timer = threading.Timer(seconds, fn, args)
        timer.daemon = True
        timer.start()
        self.timers.append(timer)
        return timer

    def hold(self, n: int, cancel=None):
        if cancel is not None:
            cancel.cancel()
        with self.lock:
            if n == self.held:
                return
            if n:
                self.at.setdefault(f"hold_{n}", time.time())
            self.held = n
        hold_preparers(n)

    def stop(self):
        for timer in self.timers:
            timer.cancel()
        if self.held:
            self.held = 0
            hold_preparers(0)


def cost_estimate(info: dict) -> dict:
    """Roughly what the run cost, from when each machine started and stopped, its idle time after included."""
    m, total = info.get("machines", {}), info.get("seconds", {}).get("total") or 0.0

    def span(k):
        return max(0.0, m[k][1] - m[k][0]) if k in m else 0.0
    flux = sum(span(k) + FLUX_IDLE_S for k in ("flux", "flux_2") if k in m)          # one machine per key frame
    reader = span("reader") + READER_IDLE_S if "reader" in m else 0.0               # a new outfit's words read
    vace = span("vace") + VACE_IDLE_S if "vace" in m else 0.0
    l4 = sum(n * (span(k) + PREP_IDLE_S) for k, n in (("prepare_l4", PARTS), ("check_l4", 1), ("reparse_l4", PARTS))
             if k in m)
    r = RATES
    dollars = ((flux + reader) * (r["h100"] + 32 * r["gib"]) + vace * (r["h100"] + 64 * r["gib"])
               + l4 * (r["l4"] + 8 * r["gib"]) + total * (2 * r["core"] + 8 * r["gib"]))
    return {"flux_h100_s": round(flux), "reader_h100_s": round(reader), "vace_h100_s": round(vace), "l4_s": round(l4),
            "dollars": round(dollars, 2),
            "not_counted": "the small CPU helpers, and the reader when the top's wear is asked of it (tucked auto)"}


@app.function(image=work_image, volumes={"/r": runs, FLUX2_ROOT: flux2_vol}, cpu=2.0, memory=8192, timeout=3600)
def dress_video(video: bytes, garments: dict, settings: dict | None = None) -> dict:
    """The whole pipeline on one video. [garments]: see dress_key_frames. [settings]: "size" ("14b" | "14b-fast" |
    "1.3b"),
    "steps" (VACE's), "refs" (give VACE the garment pictures too: True), "back" (a back key frame when the person
    turns: True), "keys_only" (stop after the key frames: False), "fresh_keys" (dress the key frames again even if
    this video and outfit were dressed before: False), "mask" ("outline" | "loose": see envelope_mask), "reuse_run"
    (a run's name: use its frames instead of reading [video] again; its key frames must be stored), "tucked" ("no":
    the new top worn out, "yes": tucked in, the user's choice; "auto": as the person wears their own, asked of the
    48 GB reader). Returns {"files": {name: bytes}, "info": {...}}, info["cost"] an estimate of what it cost;
    everything is also kept in the runs volume under the run's name."""
    ahead = Ahead()
    try:
        result = _dress_video(video, garments, settings, ahead)
    finally:
        ahead.stop()
    info = result["info"]
    info["cost"] = cost_estimate(info)
    if "info.json" in result["files"]:
        result["files"]["info.json"] = json.dumps(info, indent=2, ensure_ascii=False).encode()
    print(f"cost estimate: ${info['cost']['dollars']} ({info['cost']})")
    return result


def _dress_video(video: bytes, garments: dict, settings: dict | None, ahead: Ahead) -> dict:
    import cv2
    import imageio
    import numpy as np

    settings = {"size": "14b", "steps": STEPS, "refs": True, "back": True, "keys_only": False, "mask": "loose",
                "tucked": "no", **(settings or {})}
    run = f"run-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    t0 = time.time()
    info = {"run": run, "settings": settings, "seconds": {}, "machines": {}}
    machines = info["machines"]                # when each kind of machine started and finished (for the cost)

    def log(text):
        print(f"[{time.time() - t0:5.0f} s] {text}")
        if settings.get("job"):                # a job from the phone app (run_job): its step, for its progress screen
            report_stage(settings["job"], text)

    def mark(stage):
        info["seconds"][stage] = round(time.time() - t0, 1)

    folder = Path(f"{RUNS_ROOT}/{run}")
    reuse = settings.get("reuse_run")
    early = None                               # the outfit's words, read in the background (outfit_text)
    if reuse:
        # A test of a later step (the mask, VACE's settings) on a video already read: the frames, labels and pose
        # points of that run are copied, not read again (saves the L4s), and its key frames must be in the store.
        import shutil
        runs.reload()
        old = Path(f"{RUNS_ROOT}/{reuse}")
        saved = old / "out" / "info.json"      # missing when the run was stopped before its end
        seconds = None if saved.exists() else video_seconds(video)
        if not (old / "points.json").exists() or not (saved.exists() or seconds):
            raise VideoProblem(f"Run {reuse} has no saved frames to reuse.")
        # "finish": a run stopped after VACE (2026-12-06, at the time limit, in the put-back) finished from its
        # saved VACE frames: no FLUX.2, no key frame check, no VACE; only the put-back's L4s.
        names = ["person", "big", "labels"] + (["gen"] if settings.get("finish") else [])
        ext = {"person": "png", "big": "jpg", "labels": "png", "gen": "png"}
        if settings.get("finish") and not all((old / f"gen_{i:03d}.png").exists() for i in range(FRAMES)):
            raise VideoProblem(f"Run {reuse} has no VACE frames to finish from.")
        log(f"{run}: reusing the frames of {reuse}" + (" and its VACE frames" if settings.get("finish") else ""))
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(FRAMES):
            for name in (f"{n}_{i:03d}.{ext[n]}" for n in names):
                shutil.copyfile(old / name, folder / name)
        shutil.copyfile(old / "points.json", folder / "points.json")
        info["video"] = (json.loads(saved.read_text())["video"] if saved.exists()
                         else {"fps": FRAMES / seconds, "seconds": round(seconds, 1)})
        info["frames_from"] = reuse
        runs.commit()
    else:
        # Checked here, on this CPU, before any GPU starts (prepare counts it again as it reads).
        seconds = video_seconds(video)
        if seconds is None:
            raise VideoProblem("The video could not be read.")
        if seconds > MAX_SECONDS:
            raise VideoProblem(f"The video is {seconds:.0f} seconds long. Choose one of 10 seconds or less.")
        if settings["tucked"] in ("yes", "no"):
            # The outfit's words need no key frame: read while the video is read. When they need the 48 GB reader
            # (a new outfit), FLUX.2 starts once the video is read (it would wait, idle, for the reader); else now.
            reader = info["reader"] = reader_needed(garments, settings["tucked"])
            log(f"the text reader is {'needed (a new outfit)' if reader else 'not needed (read before)'}")
            ahead.warm("framer")

            def words():
                begun = time.time()
                try:
                    return outfit_text(garments, log, settings["tucked"], None, ("front", "back"),
                                       ("front", "back") if reader else ("front",))
                finally:
                    if reader:
                        machines["reader"] = [round(begun - t0, 1), round(time.time() - t0, 1)]
            early = ahead.background(words)
            if not reader:
                ahead.warm_flux(1)             # FLUX.2 loads (about 64 GB) while the video is read
        log(f"{run}: reading the video ({seconds:.1f} s)")
        start = time.time()
        info["video"] = prepare.remote(video, run)
        machines["prepare_l4"] = [round(start - t0, 1), round(time.time() - t0, 1)]
    mark("frames read")
    runs.reload()
    labels = [cv2.imread(str(folder / f"labels_{i:03d}.png"), cv2.IMREAD_UNCHANGED) for i in range(FRAMES)]
    points = json.loads((folder / "points.json").read_text())
    facts = [frame_facts(labels[i], points[i]) for i in range(FRAMES)]
    for f, s in zip(facts, stillness(labels)):
        f["still"] = s
    keys = pick_keys(facts, back=settings["back"])
    info["keys"] = keys
    info["facts"] = {i: {k: round(v, 2) if isinstance(v, float) else v for k, v in facts[i].items()} for i in keys.values()}
    info["facing"] = [round(f["facing"], 2) for f in facts]
    log(f"key frames: {keys} {info['facts']}")

    # The key frames dressed once per video and outfit, and kept: a second run (another VACE size, more steps, or
    # after --keys-only) does not pay FLUX.2 again. "fresh_keys" dresses them anew.
    import hashlib
    import pickle
    # Each key frame framed as the photo engine frames a photo (the person filling it): in the video's crop the
    # person was about 70 % of the height, and FLUX.2 made them bigger and moved them (2026-12-05). What it dresses
    # is put back into the key frame at the same place (in_video).
    bigs = {side: cv2.imdecode(np.frombuffer((folder / f"big_{i:03d}.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            for side, i in keys.items()}
    boxes = {side: tight_box(labels[i], BIG_W, BIG_H) for side, i in keys.items()}
    info["key_boxes"] = boxes
    pictures = {side: cv2.imencode(".jpg", cut_box(bigs[side], boxes[side], BIG_W, BIG_H) if boxes[side] else bigs[side],
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for side in keys}

    def in_video(side, data: bytes):
        """A picture FLUX.2's size (the framed key frame, dressed) back in the key frame where it was (BGR)."""
        picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if boxes[side] is None:
            return cv2.resize(picture, (BIG_W, BIG_H), interpolation=cv2.INTER_AREA)
        return put_box(bigs[side], picture, boxes[side])
    digest = hashlib.sha256()
    for side in sorted(pictures):
        digest.update(side.encode() + pictures[side])
    for kind in sorted(garments):
        g = garments[kind]
        digest.update((g.get("front") or b"") + b"|" + (g.get("back") or b"") + repr((kind, bool(g.get("cut")), g.get("words"))).encode())
    if settings["tucked"] == "yes":            # untucked (and "auto") keep the key frames stored before the choice
        digest.update(b"|top tucked in")
    digest.update(f"|words v{WORDS_VERSION}".encode())
    kept = Path(f"{RUNS_ROOT}/keyframes/{digest.hexdigest()[:32]}.pkl")
    if kept.exists() and not settings.get("fresh_keys"):
        dressed = pickle.loads(kept.read_bytes())
        log(f"key frames dressed before for this video and outfit: reused ({kept.name})")
        info["key_frames_reused"] = True
        if not settings["keys_only"] and not settings.get("finish"):
            ahead.warm("vace", settings["size"])
    elif settings.get("finish") and (Path(f"{RUNS_ROOT}/{reuse}") / "out" / "info.json").exists():
        # 2026-12-07: a finished run put back again (a better put-back) needs no key frame, only the words it was
        # dressed with, kept in its info.json (the phone's own garment pictures can make another store key).
        before = json.loads((Path(f"{RUNS_ROOT}/{reuse}") / "out" / "info.json").read_text())
        dressed = {"words": before.get("words") or {"front": {}}, "instructions": before.get("instructions") or {},
                   "tucked": before.get("tucked"), "files": {}, "refs": []}
        log(f"key frames not in the store: finishing with the words {reuse} was dressed with")
    elif reuse and not settings.get("fresh_keys"):   # a cheap re-test must not pay FLUX.2 by surprise
        raise VideoProblem(f"The key frames of {reuse} with this outfit are not in the store: run without reuse.")
    else:
        if early is not None:                  # one FLUX.2 machine per key frame, loading while the words are read
            ahead.warm_flux(len(pictures))
        text = None
        if early is not None:
            try:
                text = early.result()
            except Exception:
                log(f"reading the outfit's words early failed (read again now):\n{traceback.format_exc()[-600:]}")

        def on_dress():                        # with the reader asked how the top is worn (auto): FLUX.2 now
            ahead.warm_flux(len(pictures))

        def on_dressed(left):                  # an L4 for the check when one key frame is back, VACE when all are
            ahead.hold(1)
            if left == 0 and not settings["keys_only"]:
                ahead.warm("vace", settings["size"])
        start = time.time()
        dressed = dress_key_frames(pictures, garments, log, tucked=settings["tucked"], flux=ahead.flux(),
                                   on_dress=on_dress, text=text, on_dressed=on_dressed,
                                   labels={side: box_labels(labels[i], boxes[side], BIG_W, BIG_H)
                                           for side, i in keys.items()})
        end = round(time.time() - t0, 1)
        machines["flux"] = [round(ahead.at.get("flux", start) - t0, 1), end]
        if len(pictures) > 1:                  # the back's machine: started early, or when the back was dressed
            machines["flux_2"] = [round(ahead.at.get("flux_2", start) - t0, 1), end]
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(pickle.dumps(dressed))
        runs.commit()
    keys = {side: i for side, i in keys.items() if side in dressed}
    info.update(keys=keys, words=dressed["words"], instructions=dressed["instructions"], tucked=dressed["tucked"])
    mark("key frames dressed")
    files = dict(dressed["files"])
    for side in keys:
        files[f"key_{side}_in_video.jpg"] = cv2.imencode(".jpg", in_video(side, dressed[side]), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

    # FLUX.2 must leave the person where they were: keep() lays the frame's own face back where it was, and VACE
    # carries the key frame through the video. When FLUX.2 moved them (it stood a walking person up straight,
    # 2026-12-05), the face sat on the collar: such a key frame is not used (the front one stops the job, before
    # VACE is paid for), unless "force".
    raws = {side: dressed["files"][f"key_{side}_raw.jpg"] for side in keys if f"key_{side}_raw.jpg" in dressed["files"]}
    pngs = [cv2.imencode(".png", cv2.resize(in_video(side, r), (W, H), interpolation=cv2.INTER_AREA))[1].tobytes()
            for side, r in raws.items()]
    start = time.time()
    if settings.get("finish"):                 # checked when the run was first made
        pngs = []
    read = Preparer().read.remote(pngs, pose=False) if pngs else []
    if pngs:
        machines["check_l4"] = [round(ahead.at.get("hold_1", start) - t0, 1), round(time.time() - t0, 1)]
    ahead.hold(0, cancel=ahead.check_timer)
    info["key_frame_match"] = {}
    for (side, _), r in zip(raws.items(), read):
        if r is not None:
            info["key_frame_match"][side] = key_match(labels[keys[side]], cv2.imdecode(np.frombuffer(r["labels"], np.uint8),
                                                                                      cv2.IMREAD_UNCHANGED))
    log(f"FLUX.2 kept the person in place: {info['key_frame_match']}")
    moved = [side for side, m in info["key_frame_match"].items() if m["head"] < KEY_HEAD_MATCH]
    if moved and not settings.get("force"):
        info["moved"] = moved
        if "front" in moved:
            info["stopped"] = ("FLUX.2 moved the person in the front key frame (their head is not where it was), so "
                               "the video was not dressed. Look at key_front_raw.jpg.")
            log(info["stopped"])
            files["info.json"] = json.dumps(info, indent=2, ensure_ascii=False).encode()
            return {"files": files, "info": info}
        keys = {side: i for side, i in keys.items() if side not in moved}
        log(f"left out, as FLUX.2 moved the person: {moved}")
    if settings["keys_only"]:
        files["info.json"] = json.dumps(info, indent=2, ensure_ascii=False).encode()
        return {"files": files, "info": info}

    # VACE's input: each frame at VACE's size, grey where it may draw; the key frames dressed, with no mask.
    log("making the masks")
    person = [cv2.cvtColor(cv2.imread(str(folder / f"person_{i:03d}.png")), cv2.COLOR_BGR2RGB) for i in range(FRAMES)]
    # "outline": the body and old clothes plus MARGIN (the first runs); "loose": envelope_mask, which hides the old
    # clothes' outline (a baggy tee's slit and back flap were copied onto the new top, 2026-12-05).
    masker = envelope_mask if settings["mask"] == "loose" else change_mask
    info["mask"] = masker.__name__
    masks = [masker(labels[i], points[i]) for i in range(FRAMES)]
    keyed = {i: cv2.cvtColor(in_video(side, dressed[side]), cv2.COLOR_BGR2RGB) for side, i in keys.items()}
    for i in (() if settings.get("finish") else range(FRAMES)):   # VACE's input: not wanted when finishing
        if i in keyed:
            frame = cv2.resize(keyed[i], (GEN_W, GEN_H), interpolation=cv2.INTER_AREA)
            draw = np.zeros((GEN_H, GEN_W), bool)
        else:
            frame = cv2.resize(person[i], (GEN_W, GEN_H), interpolation=cv2.INTER_AREA)
            draw = cv2.resize(masks[i].astype(np.float32), (GEN_W, GEN_H), interpolation=cv2.INTER_AREA) > 0.3
            frame[draw] = 128
        cv2.imwrite(str(folder / f"vace_in_{i:03d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(folder / f"vace_mask_{i:03d}.png"), (draw * 255).astype(np.uint8))
    runs.commit()
    mark("masks made")

    if settings.get("finish"):
        log(f"VACE's frames of {reuse} reused: the run is finished from them")
        info["vace"] = {"reused_from": reuse}
        info["vace_prompt"] = vace_prompt(dressed["words"]["front"])
    else:
        log(f"VACE {settings['size']} dressing the video ({settings['steps']} steps)")
        prompt = vace_prompt(dressed["words"]["front"])
        info["vace_prompt"] = prompt
        # The eight L4s that read VACE's frames start PREP_LEAD_S before VACE should be done (after its loading).
        step = STEP_SECONDS.get(settings["size"], 17.5)
        loading = max(0.0, VACE_LOAD_S - (time.time() - ahead.at["vace"])) if "vace" in ahead.at else VACE_LOAD_S
        ahead.reparse_timer = ahead.later(max(0.0, settings["steps"] * step + 15 - PREP_LEAD_S + loading), ahead.hold,
                                          PARTS)
        start = time.time()
        vace = VaceDresser(size=settings["size"]).dress.remote(run, prompt, dressed["refs"] if settings["refs"] else [],
                                                               settings["steps"])
        info["vace"] = vace
        machines["vace"] = [round(ahead.at.get("vace", start) - t0, 1), round(time.time() - t0, 1)]
    mark("video dressed")

    log("putting the room, face and hands back")
    runs.reload()
    gen = [cv2.resize(cv2.cvtColor(cv2.imread(str(folder / f"gen_{i:03d}.png")), cv2.COLOR_BGR2RGB), (W, H),
                      interpolation=cv2.INTER_CUBIC) for i in range(FRAMES)]
    gen_pngs = [cv2.imencode(".png", cv2.cvtColor(g, cv2.COLOR_RGB2BGR))[1].tobytes() for g in gen]
    start = time.time()
    read = [r for part in Preparer().read.map(shares(gen_pngs), kwargs={"pose": False}) for r in part]
    machines["reparse_l4"] = [round(ahead.at.get(f"hold_{PARTS}", start) - t0, 1), round(time.time() - t0, 1)]
    ahead.hold(0, cancel=ahead.reparse_timer)
    new_labels = [cv2.imdecode(np.frombuffer(r["labels"], np.uint8), cv2.IMREAD_UNCHANGED) if r else labels[i]
                  for i, r in enumerate(read)]
    plate = room_plate(person, labels)
    info["room_plate"] = plate is not None
    log(f"room plate: {'made (the camera stood still)' if plate is not None else 'none (the camera moved)'}")
    final = [composite(person[i], gen[i], masks[i], labels[i], new_labels[i], plate=plate) for i in range(FRAMES)]
    shown = []
    for i in range(FRAMES):                    # the mask in red, the key frames framed in green
        tint = person[i].copy()
        tint[masks[i]] = (0.55 * tint[masks[i]] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
        if i in keyed:
            cv2.rectangle(tint, (2, 2), (W - 3, H - 3), (0, 220, 0), 6)
        shown.append(tint)
    mark("put back")

    fps = info["video"]["fps"]

    def mp4(frames) -> bytes:
        path = f"/tmp/{secrets.token_hex(4)}.mp4"
        imageio.mimsave(path, list(frames), fps=fps, codec="libx264", quality=None, macro_block_size=8,
                        ffmpeg_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"])
        with open(path, "rb") as f:
            return f.read()

    files["dressed.mp4"] = mp4(final)
    files["original.mp4"] = mp4(person)
    files["side_by_side.mp4"] = mp4([np.concatenate([a, b], axis=1) for a, b in zip(person, final)])
    files["vace_raw.mp4"] = mp4([cv2.resize(g, (GEN_W, GEN_H), interpolation=cv2.INTER_AREA) for g in gen])
    files["mask.mp4"] = mp4(shown)
    info["seconds"]["total"] = round(time.time() - t0, 1)
    files["info.json"] = json.dumps(info, indent=2, ensure_ascii=False).encode()
    out_dir = folder / "out"
    out_dir.mkdir(exist_ok=True)
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    runs.commit()
    log(f"done in {info['seconds']['total']} s")
    return {"files": files, "info": info}


# --- The phone app's way in (2026-12-06) -----------------------------------------------------------------------------
# The same requests as video_engine.py's web (the MagicTryOn engine), so the app's VideoTryOnClient talks to either:
# send the video, send each garment's pictures, start a job (a top, a bottom and shoes, with the catalogue's own
# words, as outfit_video_run.py sends them), ask how it is going, fetch dressed.mp4 and original.mp4.
#     python -m modal deploy outfit_video_engine.py        (no GPU runs: machines start only when a job is started)
# "prepare" starts nothing here: a GPU warmed for someone who never presses Dress would be paid for nothing.

APP_SETTINGS = {"size": "14b-fast", "steps": 6, "refs": True, "back": True, "keys_only": False, "mask": "loose",
                "tucked": "no"}                     # as tests 12 and 13 (2026-12-06), from the phone
JOB_LIMIT_S = 780                                   # a job running longer is stopped and its machines let go (13 min)
STALE_S = JOB_LIMIT_S + 300                         # a "running" job older than this has died: it holds nothing up
APP_FILES = ("dressed.mp4", "original.mp4", "side_by_side.mp4")
ACTIVE = "_active"                                  # jobs_store: the job last started (one job at a time)
# The pipeline's log lines that begin a step the app shows. The app's steps never go backwards.
APP_STAGES = (("reading the video", "preparing your video"), ("preparing the clothes", "preparing your video"),
              ("dressing the key frames", "dressing the key frames"), ("dressing the video", "dressing the video"),
              ("putting the room", "making the video"))
STAGE_RANK = {"starting": 0, "preparing your video": 1, "dressing the key frames": 2, "dressing the video": 3,
              "making the video": 4}
STOPPED_MESSAGE = ("The new clothes could not be lined up with your video, so it was not dressed. Record it again, "
                   "standing still and facing the camera for the first second.")
BUSY_MESSAGE = "The engine is dressing another video. Try again in a few minutes."

# As video_engine.py's, so Modal reuses the one already built.
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]", "pillow")
jobs_store = modal.Dict.from_name("photo-tryon-outfit-jobs", create_if_missing=True)
progress = modal.Dict.from_name("photo-tryon-outfit-progress", create_if_missing=True)


def app_stage(text: str) -> str | None:
    """The app's step that a pipeline log line begins, or None."""
    t = text.lower()
    for words, stage in APP_STAGES:
        if words in t:
            return stage
    return None


def report_stage(job: str, text: str, store=None):
    """Keeps the app's step for [job] when the log line [text] begins one further on than the last."""
    stage = app_stage(text)
    if stage is None:
        return
    store = progress if store is None else store
    try:
        if STAGE_RANK[stage] > STAGE_RANK.get(store.get(job), 0):
            store[job] = stage
    except Exception:
        print(f"the step for the app was not kept:\n{traceback.format_exc()[-300:]}")


def short_error(e: Exception) -> str:
    """What the app shows when the engine stopped: a VideoProblem as it is, anything else its last line."""
    if type(e).__name__ == "VideoProblem":
        return str(e)
    lines = [line for line in (str(e) or type(e).__name__).strip().splitlines() if line.strip()]
    return ("The engine stopped: " + (lines[-1] if lines else type(e).__name__))[:300]


def run_app_job(jid: str, video: bytes, garments: dict, store=None, start=None, release=None,
                limit: int = JOB_LIMIT_S, timeouts=None) -> None:
    """One job from the app, start to end: dress_video with APP_SETTINGS, stopped after [limit] s. Its record in
    [store] (jobs_store) ends "done" with the files' places in the runs volume, or "error" with what to show.
    [start], [release] and [timeouts] are stand-ins in outfit_video_check.py."""
    store = jobs_store if store is None else store
    start = start or (lambda: dress_video.spawn(video, garments, {**APP_SETTINGS, "job": jid}))
    release = release or (lambda: hold_preparers(0))
    if timeouts is None:
        timeouts = (TimeoutError, modal.exception.TimeoutError)    # Modal's own is not Python's

    def update(**changes):
        rec = store[jid]
        rec.update(changes)
        store[jid] = rec
    t0 = store[jid]["t0"]
    try:
        call = start()
        try:
            result = call.get(timeout=limit)
        except timeouts:
            call.cancel()
            raise VideoProblem(f"It took longer than {limit // 60} minutes, so it was stopped. Please try again.")
        info, files = result["info"], result["files"]
        if "dressed.mp4" not in files:          # FLUX.2 moved the person in the front key frame (info["stopped"])
            raise VideoProblem(STOPPED_MESSAGE)
        folder = f"{RUNS_ROOT}/{info['run']}/out"   # dress_video kept every file there
        update(state="done", stage="done", run=info["run"], cost=info.get("cost"),
               files={name: f"{folder}/{name}" for name in APP_FILES if name in files},
               seconds={**info.get("seconds", {}), "total": round(time.time() - t0, 1)})
    except Exception as e:
        print(f"job {jid} ended with an error:\n{traceback.format_exc()[-900:]}")
        try:
            release()                           # the L4s held ready for a read let go, if it ended inside one
        except Exception:
            print(f"letting the L4s go failed:\n{traceback.format_exc()[-300:]}")
        update(state="error", stage="error", error=short_error(e), seconds={"total": round(time.time() - t0, 1)})


@app.function(image=web_image, cpu=0.5, memory=1024, timeout=JOB_LIMIT_S + 300)
def run_job(jid: str, video: bytes, garments: dict) -> None:
    """One app job as a Modal task of its own (not a thread in the web container, which may restart)."""
    run_app_job(jid, video, garments)


class AppJobs:
    """The web's state and rules, apart from FastAPI (checked on this computer by outfit_video_check.py): the videos
    and garment pictures held until a job starts (a restart loses them: the app sends them again), one job per
    video and outfit (asking twice gives the same job), and one job at a time (two would pay for two sets of GPUs)."""

    def __init__(self, store, spawn, steps=None, now=time.time):
        self.store, self.spawn, self.now = store, spawn, now
        self.steps = progress if steps is None else steps
        self.videos, self.pictures, self.names, self.versions = {}, {}, {}, {}
        self.lock = threading.Lock()

    def put_video(self, session: str, data: bytes) -> tuple[int, dict]:
        if len(data) > 80_000_000:
            return 413, {"error": "The video file is too big."}
        with self.lock:
            self.videos[session] = data
            self.versions[session] = secrets.token_hex(4)   # a new video: earlier jobs of this session not reused
        return 200, {"ok": True}

    def put_garment(self, gid: str, face: str, data: bytes) -> tuple[int, dict]:
        if face not in ("front", "back"):
            return 404, {"error": "not found"}
        if not data:
            return 400, {"error": "empty picture"}
        with self.lock:
            self.pictures[(gid, face)] = data
        return 200, {"ok": True}

    def running(self) -> str | None:
        """The job now running, if one is (a job past STALE_S has died and does not count)."""
        active = self.store.get(ACTIVE)
        j = self.store.get(active) if active else None
        if j and j.get("state") == "running" and self.now() - j.get("t0", 0) < STALE_S:
            return active
        return None

    def start(self, q: dict) -> tuple[int, dict]:
        session = q.get("session")
        if session not in self.videos:
            return 400, {"error": "video not uploaded"}
        chosen = {kind: q[kind] for kind in ("top", "bottom", "shoe") if q.get(kind)}
        if not chosen:
            return 400, {"error": "no garment chosen"}
        for gid in chosen.values():
            if (gid, "front") not in self.pictures:
                return 400, {"error": f"garment {gid} not uploaded"}
        name = "|".join([session, self.versions.get(session, "")] + [chosen.get(k, "-") for k in ("top", "bottom", "shoe")])
        with self.lock:
            jid = self.names.get(name)
            if jid is not None and (self.store.get(jid) or {}).get("state") in ("running", "done"):
                return 200, {"job": jid}
            if self.running():
                return 409, {"error": BUSY_MESSAGE}
            # As outfit_video_run.py sends them: the catalogue's pictures are cut out already, and its words are used
            # as they are (no reader for them; the key frames dressed with them before are reused).
            garments = {kind: {"front": self.pictures[(gid, "front")], "back": self.pictures.get((gid, "back")),
                               "cut": True, "words": q.get(f"{kind}_words") or None, "id": gid}
                        for kind, gid in chosen.items()}
            jid = secrets.token_hex(6)
            self.store[jid] = {"id": jid, "state": "running", "stage": "starting", "files": {}, "seconds": {},
                               "error": None, "t0": self.now(), "outfit": chosen}
            self.store[ACTIVE] = jid
            self.names[name] = jid
            video = self.videos[session]
        self.spawn(jid, video, garments)
        return 200, {"job": jid}

    def status(self, jid: str) -> tuple[int, dict]:
        j = self.store.get(jid) if jid != ACTIVE else None
        if j is None:
            return 404, {"error": "not found"}
        state, stage, error = j["state"], j["stage"], j["error"]
        if state == "running":
            if self.now() - j["t0"] > STALE_S:
                state, stage, error = "error", "error", "The engine stopped answering. Please try again."
            else:
                try:
                    stage = self.steps.get(jid) or stage
                except Exception:
                    pass
        return 200, {"id": jid, "state": state, "stage": stage, "seconds": j["seconds"], "error": error,
                     "elapsed": round(self.now() - j["t0"], 1)}

    def file(self, jid: str, name: str) -> str | None:
        """Where [name] of a finished job is (in the runs volume), or None."""
        if name not in APP_FILES:
            return None
        return ((self.store.get(jid) if jid != ACTIVE else None) or {}).get("files", {}).get(name)


# 2 cores and 2 GB, as video_engine.py's web (sending the videos back crawled on one core's slice). Idle for 5 min
# it stops: the videos it held go with it, and the app sends them again (it does on a 400).
@app.function(image=web_image, secrets=[modal.Secret.from_name("photo-tryon-key")], volumes={RUNS_ROOT: runs},
              cpu=2.0, memory=2048, max_containers=1, scaledown_window=300, timeout=3600)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    key = os.environ["TRYON_KEY"]
    api = FastAPI()
    jobs = AppJobs(jobs_store, lambda jid, video, garments: run_job.spawn(jid, video, garments))

    def answer(code: int, body: dict):
        return JSONResponse(body, status_code=code)

    @api.middleware("http")
    async def check_key(request: Request, call_next):
        parts = [p for p in request.url.path.split("/") if p]
        if len(parts) < 2 or parts[0] != "k" or parts[1] != key:
            return answer(403, {"error": "wrong key"})
        return await call_next(request)

    @api.get("/k/{k}/health")
    def health():
        return {"ok": True, "model": "FLUX.2 key frames + Wan2.1-VACE-14B", "max_seconds": 10, "shoes": True,
                "busy": jobs.running() is not None}

    @api.put("/k/{k}/video/{session}")
    async def put_video(session: str, request: Request):
        return answer(*jobs.put_video(session, await request.body()))

    @api.post("/k/{k}/prepare/{session}")
    def post_prepare(session: str):
        """The app calls this as soon as the video is sent. Nothing is started early here (see above)."""
        if session not in jobs.videos:
            return answer(400, {"error": "video not uploaded"})
        return {"ok": True}

    @api.put("/k/{k}/garment/{garment}/{face}")
    async def put_garment(garment: str, face: str, request: Request):
        return answer(*jobs.put_garment(garment, face, await request.body()))

    @api.post("/k/{k}/job")
    def post_job(q: dict):
        return answer(*jobs.start(q))

    @api.get("/k/{k}/job/{jid}")
    def get_job(jid: str):
        return answer(*jobs.status(jid))

    @api.get("/k/{k}/job/{jid}/file/{name}")
    def get_file(jid: str, name: str):
        path = jobs.file(jid, name)
        if not path:
            return answer(404, {"error": "not found"})
        if not os.path.exists(path):
            runs.reload()                     # written by the job's container since this one last looked
        if not os.path.exists(path):
            return answer(404, {"error": "not found"})
        with open(path, "rb") as f:
            return Response(f.read(), media_type="video/mp4")

    return api
