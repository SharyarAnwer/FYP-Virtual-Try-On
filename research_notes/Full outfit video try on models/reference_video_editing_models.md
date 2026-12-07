# Open reference-guided video editing / inpainting foundation models for full-outfit video try-on (state as of Dec 2026)

## 1. Wan VACE family (Wan2.1 VACE 1.3B/14B, Wan2.2 VACE-Fun, Wan2.2-Animate): masked inpainting + reference images, limits, VRAM, speed, quality, license

### Takeaway
Wan2.1-VACE (1.3B / 14B, Apache-2.0) is the only widely used open model whose design combines a per-pixel mask, the source video and several reference images in a single pass (reference-inpainting / "Swap Anything" = R2V + MV2V). It is limited to about 81 frames (480p for 1.3B, up to 720p for 14B). Wan2.2 VACE-Fun A14B is community-rated better, but its official README does not document mask or multi-reference behaviour. Wan2.2-Animate "replace" mode swaps the whole character, not just the garments. Known weaknesses: reference detail fidelity, and a trade-off between keeping identity and changing clothes. There are no published H100 timings; the paper gives ~260 s on 8 GPUs at 25 steps.

### Cited Findings
**Wan2.1 VACE: tasks, mask and reference mechanics**
- The VACE repo lists three task families: reference-to-video (R2V), video-to-video editing (V2V) and masked video-to-video editing (MV2V). Inpainting is a preprocessing task (`--task inpainting --mode bbox ...`). Inference takes `--src_video`, `--src_mask` and `--src_ref_images` (plural). — [VACE GitHub](https://github.com/ali-vilab/VACE)
- Released models: VACE-Wan2.1-1.3B-Preview and VACE-LTX-Video-0.9 (31 Mar 2025); Wan2.1-VACE-1.3B and Wan2.1-VACE-14B (14 May 2025). ICCV 2025 acceptance on 26 Jun 2025. The repo does not mention Wan2.2. — [VACE GitHub](https://github.com/ali-vilab/VACE)
- Approximate sizes (frames x H x W): Wan 1.3B "~81 x 480 x 832"; Wan 14B "~81 x 720 x 1280"; LTX-Video-0.9 "~97 x 512 x 768". The repo says "The input supports any resolution". — [VACE GitHub](https://github.com/ali-vilab/VACE)
- Licenses: repo Apache-2.0; Wan2.1-VACE models Apache-2.0; VACE-LTX-Video-0.9 RAIL-M ("All models inherit the license of the original model"). — [VACE GitHub](https://github.com/ali-vilab/VACE)
- The paper's Video Condition Unit is V = [T; F; M]: text, context frames (RGB in [-1, 1]) and binary masks. Mask 1 = regenerate, 0 = keep. Frames are split into reactive Fc = F x M (to change) and inactive Fk = F x (1 - M) (to keep), and the two streams are encoded separately ("concept decoupling"). — [VACE paper, arXiv 2503.07598](https://arxiv.org/html/2503.07598)
- Reference images are VAE-encoded separately and prepended along the time axis, each with an all-zero mask. Their latents are removed at decode. Multiple references are supported: the formula uses {r1...rl}, and training moved "from single input reference frames to multiple input reference frames". — [VACE paper](https://arxiv.org/html/2503.07598)
- Composite tasks include "reference-inpainting" and the Figure-4 labels "reference-, move-, animate-, swap-, and expand-anything". — [VACE paper](https://arxiv.org/html/2503.07598)
- Limitations stated by the paper: quality depends on the base model; identity is "not fully maintained in reference generation"; control in compositional tasks is incomplete. Unmasked-region quality is not discussed. — [VACE paper](https://arxiv.org/html/2503.07598)
- Training used ~720p for the Wan-based model on 128 A100s. Inference: Wan-based ~260 s on 8 GPUs with 25 steps; LTX-based ~24 s for 40 steps on one A100 (~5 s video). — [VACE paper](https://arxiv.org/html/2503.07598)
- In ComfyUI, `WanVaceToVideo` takes a control video, control masks and a reference image as separate optional inputs. VACE "supports inputting multiple reference images in a single image", so several items are stitched onto one canvas. 14B supports 480P and 720P; 1.3B is 480P only. The 14B fp16 file is ~32 GB and the 1.3B ~7 GB. The doc says it is being revised. — [ComfyUI VACE docs](https://docs.comfy.org/tutorials/video/wan/vace)
- A ComfyUI jacket-swap workflow with VACE puts the mask through "Grow Mask With Blur" (KJNodes) for "a softer transition to the actual pixels in the original video". A public HF dataset stores VACE-style triplets (source video, mask video, reference garment image + prompt) for garment overlay. — [Search summary of VACE swap workflows / oxen.ai VACE guide](https://ghost.oxen.ai/how-to-use-wan-2-1-vace-to-generate-hollywood-level-video-edits/); [HF dataset metadata_vace.csv](https://huggingface.co/datasets/shivank21/training_densepose_data_final/raw/main/metadata_vace.csv)

**VACE quality issues reported**
- Runpod: the "strength" setting trades likeness against change. In their red dress to blue dress example, high strength keeps the likeness but won't change the dress colour; low strength changes the dress but may alter the likeness. Consistency is best with simple poses, diffuse light, "stable clothing without complex textures" and short clips. They recommend LoRAs for complex costumes. — [Runpod: Dos and don'ts of VACE](https://www.runpod.io/blog/the-dos-and-donts-of-vace)
- Runpod says 81 frames is the "sweet spot" and that RIFLEx length extension does not work with VACE. — [Runpod](https://www.runpod.io/blog/the-dos-and-donts-of-vace)
- DreamSwapV benchmark (100 Pexels videos, 167 subjects, including a garment category of 1,045 instances): VACE scored 39.66% on reference appearance vs 45.22% for DreamSwapV, and 2.09 vs 3.35 on user-rated reference detail. Total average: DreamSwapV 71.41%, Kling 1.6 68.63%, HunyuanCustom 68.61%, VACE 66.01%, AnyV2V 65.30%. The authors say unified models like VACE "underperform mainly in reference detail and dynamic degree, occasionally inserting incorrect or static subjects". In a "Coat ⇒ Coat" example "all baselines fail to keep the reference appearance". — [DreamSwapV, arXiv 2508.14465](https://arxiv.org/html/2508.14465v1)
- On the instruction-editing benchmark OpenVE-Bench, VACE 14B scored 1.17 overall (Seed1.6-VL judge) vs Runway Aleph 3.50. VACE is not built for text-instruction editing, so this score says little about masked reference inpainting. — [OpenVE-3M, arXiv 2512.07826](https://arxiv.org/html/2512.07826v3)
- Community tip: "Latent noise techniques can eliminate VACE masking degradation, allowing seamless object insertion into videos". — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)

**Wan2.2 VACE-Fun A14B**
- VideoX-Fun describes Wan2.2-VACE-Fun-A14B as "Control weights for Wan2.2 trained using the VACE scheme (based on the base model Wan2.2-T2V-A14B)". It supports Canny/Depth/Pose/MLSD/trajectory control and "video generation by specifying the subject", at 512/768/1024 and "81 frames at 16 FPS". The README does not mention masks, inpainting or multiple references. The repo is Apache-2.0; the weights' license is not stated there. — [VideoX-Fun GitHub](https://github.com/aigc-apps/VideoX-Fun)
- There is a `pipeline_wan2_2_vace_fun.py`, and hosted APIs offer a "wan2.2 vace fun a14b inpainting" endpoint (source image + mask + reference video). So mask inpainting is exposed in practice. — [HF Space code](https://huggingface.co/spaces/akhaliq/Z-Image-Turbo-controlnet/blob/a69f3abd2902dc4e6e6e2070d38a305a40409d4d/videox_fun/pipeline/pipeline_wan2_2_vace_fun.py); [AIMLAPI docs](https://docs.aimlapi.com/api-references/video-models/alibaba-cloud/wan2.2-vace-fun-a14b-inpainting-image-to-video)
- Community verdict (Ablejones): Fun VACE 2.2 is "Better in every way from testing, even ignoring the extra High Noise part". This is anecdotal. — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)
- There is a ComfyUI tutorial on Wan 2.2 VACE object swap with a reference image (GGUF Q5). A user reported the swap worked but needed an extra prompt line about shoes. — [aistudynow Wan 2.2 VACE object swap](https://aistudynow.com/wan-2-2-vace-object-swap-with-an-image-in-comfyui-gguf-q5/) (via search summary)

**Wan2.2-Animate-14B (replace mode)**
- Replace mode "replaces the character image with the input video". Preprocessing uses `--replace_flag --iterations 3 --k 7 --w_len 1 --h_len 1` and `--resolution_area 1280 720`; generation adds `--use_relighting_lora`. Single-GPU runs use `--offload_model True --convert_model_dtype`; multi-GPU uses `--ulysses_size 4/8`; FlashAttention3 on Hopper. License: Apache 2.0. The efficiency table is an image, so no numbers were extracted. — [HF Wan2.2-Animate-14B](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B)
- The Relighting LoRA was trained on IC-Light-augmented data to adapt the inserted character to scene lighting and colour tone. — [Wan-Animate paper, arXiv 2509.14055](https://arxiv.org/html/2509.14055v1)
- ComfyUI replacement workflows grow the character mask by 10 px before generation (SAM2-based masking is reported in community guides). — [ComfyUI Wan2.2 Animate docs](https://docs.comfy.org/tutorials/video/wan/wan2-2-animate) (via search summary)
- Kijai and Hashu: "WanAnimate is generally too strong and ruins prompt following". It uses a 1-frame-overlap sliding window for long videos. — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)

### Inferences
- VACE (2.1 14B, or 2.2 VACE-Fun A14B) is the most direct open fit for "mask top + trousers + shoes, give 3 reference crops, keep the rest". The mask channel tells the model to keep 0-regions, and several references can go either in `src_ref_images` (native repo) or stitched on one canvas (ComfyUI).
- Wan-Animate replace mode is not a garment-only editor: it re-renders the whole masked character. A possible route is to make a still of the user already wearing the outfit (e.g. with a photo try-on model), use it as the Animate reference, then composite only the garment regions back. This is a hypothesis, not a documented workflow.
- Reference fidelity for fine detail (logos, stripes) is VACE's documented weak point (DreamSwapV numbers, the "Coat ⇒ Coat" failure). Expect simplified prints unless a per-garment LoRA or a strong first-frame anchor is used.

### Gaps
- No official VRAM or runtime table for Wan2.1-VACE-14B or Wan2.2-VACE-Fun on a single H100 was found. The only figures are the paper's "~260 s, 8 GPUs, 25 steps" (GPU type not stated) and RTX 4090 numbers (section 5).
- The Wan2.2 VACE-Fun README does not state mask semantics, maximum number of references or the weights' license. Confirm on its HF model card.
- No source states the grey fill value VACE preprocessing writes into masked pixels. The paper only says empty frames default to 0, i.e. mid-grey in [-1, 1].
- No sign of a "Wan2.5/2.6 VACE" open release. VideoX-Fun lists no Wan2.5/2.6 weights; it lists Z-Image, Qwen-Image-2.1 and LTX-2 as other recent bases. Wan2.5/2.6 appear to be API-only, but this was not verified.

## 2. Other candidates: which accept mask + reference image(s)?

### Takeaway
Only a few open models take both a mask and a reference image: VACE (Wan2.1 / 2.2-Fun), HunyuanCustom video-driven editing (mask video + one reference image, 80 GB peak at 720p x 129 frames), DreamSwapV (research, weights unconfirmed), and Wan-Animate (whole-character mask). The newer 2026 instruction + reference editors take a reference image but no mask, so they regenerate the whole frame and can leak edits to other regions:
- Bernini-R (ByteDance, Apache-2.0, Wan2.2-A14B based, has a garment-swap `rv2v` example)
- Kiwi-Edit (NUS, MIT code, Wan2.2-5B)
- JoyAI-Video-Edit 1.1 (JD, 16B, Apache-2.0, RV2V)
- Lucy-Edit-Dev (text only, non-commercial)

Phantom, MAGREF and SkyReels-A2 generate new videos from references and do not edit an existing video.

### Cited Findings
**Mask + reference capable**
- HunyuanCustom video-driven mode "replaces an object in an input video with the subject from a reference image". The mask is a separate mask video (`--mask-video`) with `--expand-scale` (5 in the example). Only single `--ref-image` examples exist; multi-subject is still a plan item. Peak memory: 720x1280x129f = 80 GB, 512x896x129f = 60 GB; minimum 24 GB at 720p "but very slow"; 8 GB via WanGP (13 Jun 2025). Editing weights (`hunyuancustom_editing_720P`, built on OmniV2V) released 6 Jun 2025. ComfyUI support through Kijai's HunyuanVideoWrapper. The license file text was not extracted. — [HunyuanCustom GitHub](https://github.com/Tencent-Hunyuan/HunyuanCustom)
- DreamSwapV: mask-guided, subject-agnostic swapping built on Wan-I2V-14B. The user gives a first-frame mask; the model conditions on per-frame mask sequences. Up to 720p; long videos via overlapping segments. Its benchmark beat VACE, HunyuanCustom, AnyV2V and Kling 1.6 (numbers in section 1). Code/weights release was not stated in the paper text read. — [DreamSwapV arXiv 2508.14465](https://arxiv.org/html/2508.14465v1)

**Reference + instruction, no mask (whole-frame regeneration)**
- Bernini-R (ByteDance): renderer of the Bernini MLLM-planner + DiT system. Tasks: t2i, i2i, t2v, v2v/mv2v, `rv2v` ("reference-image-guided video editing"; one example replaces a garment in a source video from a reference image) and `r2v` ("one or more reference images"). Masks are not mentioned. Base: Wan2.2-T2V-A14B (VAE, UMT5, transformer). Default 480p at 16 fps (`--max_image_size 848`); the rv2v example uses `--num_frames 121 --fps 24 --max_image_size 1280`. Reference environment is an H100; VRAM and runtime not stated. Apache-2.0; diffusers format available. — [HF ByteDance/Bernini-R](https://huggingface.co/ByteDance/Bernini-R)
- Bernini-R weights released 1 Jun 2026, a 1.3B renderer on 9 Jun 2026. Official ComfyUI templates and GGUF ports exist. Paper: arXiv 2605.22344. — [Bernini GitHub](https://github.com/bytedance/Bernini); [ComfyUI Bernini-R tutorial](https://docs.comfy.org/tutorials/video/bytedance/bernini-r.md) (via search summary)
- Kiwi-Edit (Show Lab NUS, arXiv 2603.02175, 2 Mar 2026): inputs are source video + instruction, plus a reference image for reference-guided editing. No mask input is mentioned. Qwen2.5-VL-3B + Wan2.2-TI2V-5B; trained at 600x600 and 720x1280 with 81 frames; inference up to 81 frames and 921,600 max pixels. Code MIT; weights license not stated. Code and weights released 3 Mar 2026. Dataset: RefVIE, 477K quadruplets covering local edits and background replacement. — [Kiwi-Edit GitHub](https://github.com/showlab/Kiwi-Edit); [HF paper page](https://huggingface.co/papers/2603.02175)
- JoyAI-Video-Edit (JD): 16B autoregressive diffusion transformer with an MLLM condition encoder (MiMo-VL dependency). Inputs: instruction + video or live stream, and reference images (RV2V). Masks are not mentioned. 840x480 and 720p; "up to 30 FPS end-to-end at 720 × 1248"; 24 FPS at 840x480 on one RTX 5090 (32 GB); 16 FPS at 720p on one RTX PRO 6000. Apache-2.0. Timeline: checkpoints 5 Aug 2026; upgraded RV2V checkpoint 14 Aug; training scripts 9 Oct; JoyAI-Video-Edit-1.1 on 9 Nov 2026; a "community virtual try-on project" listed on 3 Dec 2026. README says a stronger version focused on RV2V is in development; Diffusers support is TODO; ComfyUI integration is unofficial and tested only on an older checkpoint. — [JoyAI-Video-Edit README](https://raw.githubusercontent.com/jd-opensource/JoyAI-Video-Edit/main/README.md)
- JoyAI press and paper claims: ~30 FPS 720p on a single B200. Human raters preferred it over four streaming editors (81-90%), and it narrowly beat offline Bernini-R (48% vs 44%). These are vendor claims. — [aiweekly](https://aiweekly.co/alerts/jds-16b-joyai-video-edit-streams-720p-edits-at-30-fps-on-b200); [arXiv 2608.03974](https://arxiv.org/abs/2608.03974)
- Lucy-Edit-Dev (Decart): ~5B on Wan2.2-5B. Input is video + text only ("Pure text instructions — no finetuning, no masks required"); no reference-image input documented. Example: 832x480, 81 frames, exported at 24 fps. Clothing examples include "Change the shirt to a kimono..." (rated best) and "Put her in a clown outfit". Limits: colour changes have "mixed reliability"; global transforms may alter identity. License: "lucy-edit-dev-model-non-commercial-license". Released 18 Sep 2025. — [HF Lucy-Edit-Dev](https://huggingface.co/decart-ai/Lucy-Edit-Dev)
- A Lucy Edit 1.1 Dev checkpoint also exists on HF (seen only via a mirror; not read). — [Mirror listing](https://hg.istephan-squireso.workers.dev/decart-ai/Lucy-Edit-1.1-Dev)

**Instruction-editing benchmark (OpenVE-Bench, Seed1.6-VL judge, overall score)**

| Model | Params | Resolution | Overall |
|---|---|---|---|
| Runway Aleph (closed) | – | 1280x720 | 3.50 |
| OpenVE-Edit | 5B | 1280x704 | 2.41 |
| ICVE | 13B | 384x240 | 2.25 |
| VideoCoF | 14B | 1280x704 | 2.24 |
| DITTO | 14B | 832x480 | 2.06 |
| Lucy-Edit | 5B | 1280x704 | 1.95 |
| Señorita | 5B | 800x448 | 1.90 |
| AnyV2V | 3.7B | 512x512 | 1.41 |
| InsViE | 2B | 720x480 | 1.40 |
| VACE | 14B | 1280x720 | 1.17 |
| OmniVideo | 1.3B | 640x352 | 1.02 |

- The paper notes failures such as Lucy-Edit changing the clothing of all three people in a clip (edit leakage) and DITTO darkening a dog's fur. Whether OpenVE-Edit weights are released is not stated in the text read. — [OpenVE-3M arXiv 2512.07826](https://arxiv.org/html/2512.07826v3)

**Reference-to-video generators (no source-video editing)**
- Phantom supports up to 4 reference images; its 14B was trained at 480p and is less stable at higher resolutions. MAGREF recommends ~70 GB VRAM (multi-GPU via FSDP, FP8 variant). — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)
- MAGREF: "Masked Guidance for Any-Reference Video Generation with Subject Disentanglement". The "mask" here separates reference subjects; it is not a source-video edit mask. — [MAGREF arXiv 2505.23742](https://arxiv.org/pdf/2505.23742)

**Other 2026 mask-based pipelines**
- CoinVE-200K (arXiv 2608.17566) builds compositional-edit data "in a mask-guided manner" with a fine-tuned Wan2.2-Animate-14B or VACE. Model weights not confirmed. — [CoinVE-200K](https://arxiv.org/pdf/2608.17566) (via search summary)
- LoRA-Edit (ICLR 2026): first-frame-guided editing with mask-aware LoRA fine-tuning per video. — [arXiv 2506.10082](https://arxiv.org/pdf/2506.10082) (via search summary)

**Closed systems (context only)**
- Runway Aleph tops OpenVE-Bench (3.50). Kling 1.6 scored 68.63% on DreamSwapV. Neither is open. — [OpenVE-3M](https://arxiv.org/html/2512.07826v3); [DreamSwapV](https://arxiv.org/html/2508.14465v1)

### Inferences
Summary of the cited findings (blank = not found):

| Model | Edits existing video | Mask input | Ref image(s) | Multi-ref | Base / size | Max res / frames | VRAM | License |
|---|---|---|---|---|---|---|---|---|
| Wan2.1-VACE-14B | yes | yes (pixel mask video) | yes | yes | Wan2.1 14B | 720p, ~81 f | 14B fp16 file ~32 GB; 20-48 GB+ reported | Apache-2.0 |
| Wan2.1-VACE-1.3B | yes | yes | yes | yes | Wan2.1 1.3B | 480p, ~81 f | ~8 GB official | Apache-2.0 |
| Wan2.2-VACE-Fun-A14B | yes | yes (via pipeline/API) | yes ("subject") | unclear | Wan2.2 A14B MoE | 512-1024, 81 f @16 fps | | repo Apache-2.0; weights unclear |
| Wan2.2-Animate-14B (replace) | yes | auto character mask | 1 character image | no | Wan2.2 14B | 1280x720 area | | Apache-2.0 |
| HunyuanCustom (video-driven) | yes | yes (mask video) | yes | single in practice | HunyuanVideo 13B | 720x1280, 129 f | 80 GB peak (60 GB at 512p) | not extracted |
| DreamSwapV | yes | yes (first-frame mask) | yes | 1 | Wan-I2V-14B | 720p | | weights unconfirmed |
| Bernini-R | yes | not mentioned | yes (rv2v; garment example) | r2v yes | Wan2.2-A14B (+1.3B) | 480p default; 720p/121 f example | | Apache-2.0 |
| Kiwi-Edit | yes | no | yes | 1 | Wan2.2-5B + Qwen2.5-VL-3B | 720x1280, 81 f | | code MIT; weights unclear |
| JoyAI-Video-Edit 1.1 | yes (streaming) | no | yes (RV2V) | | 16B AR-diffusion | 720p, open length | fits 32 GB RTX 5090 at 480p | Apache-2.0 |
| Lucy-Edit-Dev | yes | no | no | – | Wan2.2-5B | 832x480, 81 f | | non-commercial |
| Phantom / MAGREF / SkyReels-A2 | no (generation) | – | yes | yes (Phantom ≤4) | Wan-based | 480p (Phantom) | MAGREF ~70 GB | |

- For "change only the clothes and shoes, leave legs, face and background alone", the mask-capable models (VACE, Wan2.2 VACE-Fun, HunyuanCustom editing, DreamSwapV if released) are the only ones that enforce locality structurally. The instruction + reference editors (Bernini-R, Kiwi-Edit, JoyAI, Lucy-Edit) rely on the model choosing where to edit. That is the likely source of the repainted legs seen earlier with JoyAI, consistent with the Lucy-Edit "all three people" leakage in OpenVE.
- Bernini-R is the strongest new open candidate for reference fidelity: an offline A14B model with an explicit garment-swap rv2v example. It can still be combined with a post-hoc mask composite (see section 4).

### Gaps
- Not verified this session (from background knowledge only; check before citing):
  - VideoPainter: CogVideoX-5B, context encoder + ID resampling, mask inpainting, no garment reference.
  - MiniMax-Remover: Wan-based object removal only.
  - Señorita-2M: dataset plus experts, CogVideoX-based.
  - Ditto / Editto: Ditto-1M data, VACE-14B based, instruction only.
  - AnyV2V / I2VEdit: training-free first-frame edit plus propagation.
  - LTX-Video conditioning: frame/keyframe conditioning, no garment reference.
  - UniVerse, EditVerse, UniVideo, InstructX: weight-release status unknown.
- SkyReels-A2 specifics (refs, VRAM, license) were not fetched.
- HunyuanCustom license text was not extracted. It is believed to be the Tencent Hunyuan Community License with territorial exclusions; unverified.
- Not confirmed: whether DreamSwapV and OpenVE-Edit weights are public; Kiwi-Edit's weights license.
- What JoyAI's "community virtual try-on project" (3 Dec 2026) consists of; a follow-up search found nothing.

## 3. Shoes / feet: evidence that these models can put a specific product-photo shoe on moving feet

### Takeaway
No paper, benchmark or model card found shows open video models putting a specific product-photo shoe on moving feet with consistent design fidelity. Shoes are not a category in the try-on and swap benchmarks found. The only shoe-swap examples are from hosted or closed tools, plus one anecdotal Wan 2.2 VACE object-swap report that needed shoe-specific prompting. Treat shoe fidelity in video as unproven; it needs a first-hand test.

### Cited Findings
- A search for footwear video try-on found only clothing-focused work (Fashion-VDM, CatV2TON, RealVVT, SwiftTry, Virtual Fitting Room, OIE first-frame replacement). None addresses feet, shoe geometry or foot-shoe occlusion. — [Fashion-VDM](https://arxiv.org/abs/2411.00225v1); [OIE arXiv 2510.07654](https://arxiv.org/html/2510.07654v1); [CatV2TON](https://arxiv.org/html/2501.11325v1)
- DreamSwapV's benchmark has a garment category (1,045 instances) and a "Coat ⇒ Coat" example, but no shoe examples. — [DreamSwapV](https://arxiv.org/html/2508.14465v1)
- Runware's guide for PrunaAI P-Video-Edit (hosted, not open) shows "Replace the white sneaker with the shoe shown in the reference image" using a source clip plus a shoe reference. — [Runware P-Video-Edit reference images](https://runware.ai/docs/models/prunaai-p-video-edit/guides/reference-images)
- A Wan 2.2 VACE object-swap-with-image ComfyUI guide exists; one user reported it worked after adding a shoe-specific line to the prompt. — [aistudynow](https://aistudynow.com/wan-2-2-vace-object-swap-with-an-image-in-comfyui-gguf-q5/) (via search summary)
- The OIE paper names the common fix for frame-by-frame flicker: replace clothing in the first frame with an image try-on model, then let a video DiT propagate it. — [OIE arXiv 2510.07654](https://arxiv.org/html/2510.07654v1)
- Oxygen-TryOn (arXiv 2607.21694) is an "any-item" image try-on foundation model built on JoyAI-Image-Edit. It is image-only, and shoe coverage was not checked. — [Oxygen-TryOn](https://arxiv.org/pdf/2607.21694) (via search summary)
- InstructVVT (arXiv 2608.14070): instruction-driven video try-on "without auxiliary spatial priors"; input is source video + garment reference + instruction. Footwear support not checked. — [InstructVVT](https://arxiv.org/pdf/2608.14070) (via search summary)

### Inferences
- The most plausible open route for shoes: mask the shoes per frame (SAM2 tracking, dilated a little but not up the trouser hem), give VACE / VACE-Fun a tight shoe crop as reference (or a first frame already edited by an image shoe-try-on model), and composite back only the shoe mask. Small, fast-moving, often-occluded feet at 480p are a hard case for logo and stripe fidelity, given VACE's documented reference-detail weakness.
- Running the shoe pass separately from the top and bottom pass, with its own crop and a higher-resolution crop-and-paste region around the feet, would likely beat a single full-frame pass. This is untested.

### Gaps
- No quantitative or qualitative evidence of footwear fidelity for VACE, Bernini-R, Kiwi-Edit, HunyuanCustom or JoyAI on moving feet. No footwear video benchmark found.
- No open shoe-specific video try-on model found.

## 4. Pixel stability outside the edited region, and known artifacts

### Takeaway
None of the open models guarantees pixel-identical output outside the edit. All of them re-encode and decode the whole frame through the VAE, and the instruction editors regenerate it entirely. VACE's mask makes the model *aim* to keep 0-regions, but practitioners still feather the mask and composite original pixels back, and report "masking degradation". Mask-free editors (Lucy-Edit, JoyAI, Kiwi, Bernini-R) are prone to edit leakage onto other people, regions or garments. True locality comes from mask + composite in post.

### Cited Findings
- VACE mask semantics: 1 = edit, 0 = keep, with separate reactive and inactive streams. The output is still a fully generated latent video; reference latents are dropped at decode. — [VACE paper](https://arxiv.org/html/2503.07598)
- Community: "Latent noise techniques can eliminate VACE masking degradation", which implies visible degradation around and inside masked areas by default. — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)
- Jacket-swap workflows blur and grow the mask for "a softer transition to the actual pixels in the original video", i.e. a compositing step. — [VACE workflow summary / oxen.ai](https://ghost.oxen.ai/how-to-use-wan-2-1-vace-to-generate-hollywood-level-video-edits/)
- HunyuanCustom editing expands the mask (`--expand-scale 5`); Wan-Animate ComfyUI grows the mask by 10 px. Both regenerate a band around the subject. — [HunyuanCustom](https://github.com/Tencent-Hunyuan/HunyuanCustom); [ComfyUI Wan2.2 Animate](https://docs.comfy.org/tutorials/video/wan/wan2-2-animate)
- Edit leakage in mask-free editors: Lucy-Edit changed the clothing of all three people when asked to edit one. Lucy-Edit notes "global transformations may alter the subject's identity" and colour changes have "mixed reliability". — [OpenVE-3M](https://arxiv.org/html/2512.07826v3); [Lucy-Edit-Dev](https://huggingface.co/decart-ai/Lucy-Edit-Dev)
- Colour and tone artifacts:
  - FP8_fast causes colour and noise issues, and native fp8 img_embed gives "a yellowish hue" (Kijai).
  - Regular VAE decode can wash out frames; tiled decode fixed it (Screeb).
  - Long I2V chains show colour shift beyond ~1 min.
  — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)
- VACE identity and likeness trade-off with strength (see section 1). — [Runpod](https://www.runpod.io/blog/the-dos-and-donts-of-vace)
- Wan-Animate's Relighting LoRA deliberately changes colour and tone of the inserted character to match the scene, which shifts garment colours by design. — [Wan-Animate paper](https://arxiv.org/html/2509.14055v1)

### Inferences
- For the "trousers became shorts, recoloured, grey box, halo" failure class:
  - A grey box usually means the masked grey fill leaked through. Common causes: too low a denoise or strength, a mask and fill mismatch, or a model that treats grey as content.
  - A halo is the regenerated band of a dilated mask.
  - Leg rewriting comes from no mask, or a mask that covers legs.
- Mitigations:
  - Use a tight per-garment SAM2 mask, slightly dilated, without blanket expansion into the legs.
  - Give the reference crops on a clean background.
  - Paste the generated pixels back only inside a feathered mask.
  - Optionally colour-match the result to the source outside the mask.
  These are inferred practices, not benchmarked.

### Gaps
- No quantitative measurement found (e.g. PSNR of unmasked regions) for VACE, HunyuanCustom or Bernini-R.
- No documented grey-box artifact reports for VACE specifically were found in the sources read.

## 5. Practical: ComfyUI / diffusers support, acceleration, runtime for ~81 frames at 480p-720p on one H100

### Takeaway
VACE, Wan2.2 VACE-Fun, Wan-Animate, HunyuanCustom and Bernini-R all have ComfyUI paths (native or Kijai wrappers). Bernini-R, Kiwi-Edit and Lucy-Edit ship diffusers pipelines. Without acceleration, VACE-14B at 720p x 81 frames is ~40 min on an RTX 4090; the CausVid/LightX2V 4-step distillation cuts that to ~4 min. No first-party single-H100 number was found. By extrapolation, 480p x 81 frames with a 4-step LoRA would take under a minute on an H100 and 720p a few minutes, but this needs benchmarking.

### Cited Findings
- ComfyUI official numbers (RTX 4090): 720x1280, 81 frames ≈ 40 min; 640x640, 49 frames ≈ 7 min. Frame rule for first-last-frame: (length - 1) divisible by 4. Dimensions must be divisible by 16. — [ComfyUI VACE docs](https://docs.comfy.org/tutorials/video/wan/vace)
- Civitai VACE-14B workflow author: an 81-frame 720p clip took ~40 min on a 4090 without LoRA (fp16) and ~4 min with the CausVid LoRA (self-reported). ComfyUI notes CausVid trades fidelity for speed and suggests LoRA strength 0.3-0.5 if quality suffers. — [Civitai 1620800](https://civitai.com/models/1620800); [ComfyUI VACE docs](https://docs.comfy.org/tutorials/video/wan/vace) (via search summary)
- Runpod VACE timings:
  - 1.3B: officially 8.19 GB VRAM (real use higher); a 5 s 480p video in ~4 min on a 4090.
  - 30 steps: ~4 min at 480x832, ~16 min at 720x1280, ~64 min at 1080x1920.
  - 14B "often needs 48GB or more" VRAM.
  - Example settings: 832x480, 85 frames, strength 0.8, 20 steps, CFG 1.5, shift 4.9, euler.
  — [Runpod](https://www.runpod.io/blog/the-dos-and-donts-of-vace)
- Conflicting VRAM estimates for VACE 14B:
  - ~20 GB (Banodoco KB, likely fp8 or offload)
  - ~38 GB at FP16, ~9.4 GB at INT4 (Spheron estimate)
  - 48 GB+ (Runpod)
  — [Banodoco](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html); [Spheron](https://www.spheron.network/tools/gpu-recommender/QuantStack/Wan2.1_14B_VACE-GGUF/); [Runpod](https://www.runpod.io/blog/the-dos-and-donts-of-vace)
- Acceleration options:
  - CausVid takes 50 steps down to 4 via DMD (LoRA V1, V1.5, V2).
  - LightX2V gives 4-step distilled generation without CFG; a reported 1.9x speedup on H100 and 1.5x on 4090D single-GPU.
  - LightX2V + FastWan at 2 steps took 31.49 s vs 70.63 s for LightX2V alone at 4 steps (RTX 5090, VRGameDevGirl84).
  - Use shift=5 for distilled LoRAs (spacepxl).
  - CFG 1.0 skips the unconditional pass (Kijai).
  - Undistilled guidance: 30-50 steps, 50 noticeably better than 30.
  — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)
- LightX2V repo H100 per-step figures for a different multi-GPU config: 0.75 s/it on 8 GPUs with CFG, 0.39 s/it without CFG. — [LightX2V GitHub](https://github.com/ModelTC/LightX2V) (via search summary)
- VACE paper: Wan-based inference ~260 s on 8 GPUs at 25 steps. — [VACE paper](https://arxiv.org/html/2503.07598)
- HunyuanCustom 720p x 129 f peaks at 80 GB, so it fits one H100 80 GB with no headroom; 512p x 129 f needs 60 GB. — [HunyuanCustom](https://github.com/Tencent-Hunyuan/HunyuanCustom)
- JoyAI-Video-Edit runs in real time: ~30 FPS at 720p on a B200, 16 FPS at 720p on an RTX PRO 6000, 24 FPS at 480p on an RTX 5090. — [JoyAI README](https://raw.githubusercontent.com/jd-opensource/JoyAI-Video-Edit/main/README.md); [aiweekly](https://aiweekly.co/alerts/jds-16b-joyai-video-edit-streams-720p-edits-at-30-fps-on-b200)
- Integration status:
  - Bernini-R: diffusers (pinned diffusers==0.35.2), FlashAttention-3 on Hopper, ComfyUI templates and GGUF.
  - Kiwi-Edit: diffusers checkpoints (linyq/kiwi-edit-5b-instruct-reference-diffusers, reference-only variant).
  - Lucy-Edit: diffusers PR merged; ComfyUI nodes exist from Decart.
  - HunyuanCustom: Kijai HunyuanVideoWrapper.
  - VACE and Wan-Animate: native ComfyUI templates.
  — [Bernini-R HF](https://huggingface.co/ByteDance/Bernini-R); [Kiwi-Edit HF](https://huggingface.co/linyq/kiwi-edit-5b-instruct-reference-diffusers/blob/main/README.md); [Lucy-Edit-Dev](https://huggingface.co/decart-ai/Lucy-Edit-Dev); [Decart ComfyUI](https://comfy.icu/extension/DecartAI__Lucy-Edit-ComfyUI); [HunyuanCustom](https://github.com/Tencent-Hunyuan/HunyuanCustom)

### Inferences
- Rough H100 estimate for VACE-14B (assumption: an H100 at bf16 is ~2-3x an RTX 4090 for these DiTs, and 4-step distillation is ~10x fewer model evaluations than 40 steps with CFG). 720p x 81 frames would take roughly 1.5-4 min with a CausVid/LightX2V 4-step LoRA vs ~15-20 min undistilled. 480p x 81 frames would be roughly 4x cheaper again, under a minute distilled. These are extrapolations, not measurements.
- Wan2.2 A14B-based variants (VACE-Fun A14B; Bernini-R, which loads Wan2.2-T2V-A14B weights) use the two-expert high-noise/low-noise design. Both experts' weights must be resident or swapped, which pushes 720p toward the 80 GB ceiling on one H100 unless fp8 or offload is used. Not verified with numbers. Wan2.2-Animate-14B is a single 14B model, not A14B; unverified.
- For a mobile app backend on Modal, VACE-14B or VACE-Fun-A14B at 480p-576p, 81 frames, 4-8 steps with a distillation LoRA, plus a SAM2 mask and post-hoc composite, is the most locality-safe and time-bounded open configuration found. Bernini-R rv2v is worth an A/B test for reference fidelity, with compositing.

### Gaps
- No measured single-H100 runtime or peak-VRAM figures for:
  - Wan2.1-VACE-14B
  - Wan2.2-VACE-Fun-A14B
  - Wan2.2-Animate replace (its table is an image)
  - Bernini-R
  - Kiwi-Edit
  - DreamSwapV
- No measurement of how distillation LoRAs (CausVid, LightX2V, Lightning) affect VACE reference fidelity for logos and stripes.
- TeaCache / MagCache effects on VACE masked editing were not found.
