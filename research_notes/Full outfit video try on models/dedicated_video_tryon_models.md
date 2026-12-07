# Dedicated video virtual try-on (VVT) models with open code/weights, as of December 2026

Scope note: these notes come from web reading only (arXiv papers, project pages, GitHub READMEs and issues, Hugging Face cards). Nothing was downloaded. Dates are from the sources. "Not stated" means the source was checked and the number was missing.

## 1. Which open video try-on models exist and can actually be used (weights + inference code released)?

### Takeaway
Only a few dedicated video try-on models have both inference code and weights public: MagicTryOn (14B, 1.3B, Turbo), OmniTryOn, Eevee (a LoRA on Wan2.1-VACE-14B), CatV2TON (weights on HF, but the GitHub repo returned 404 when I checked), ViViD, SwiftTry, and 3DV-TON (partial). The newer and stronger papers (DreamVVT, TripVVT, InstructVVT, Dress&Dance, Virtual Fitting Room, LiveVVT, BooM-VVT, FlowVVTON, Vanast) have no released model. Several of them use MagicTryOn as a baseline or as their backbone.

### Catalogue (usable = inference code + weights public)

| Model | Year / venue | Backbone | Usable? | Notes |
|---|---|---|---|---|
| MagicTryOn (vivoCameraResearch) | arXiv May 2025; code 9 Jun 2025 | Wan2.1 14B DiT | YES (14B; 1.3B added 26 Dec 2025; Turbo added 19 Apr 2026) | CC BY-NC-SA 4.0 |
| OmniTryOn (Xi'an Jiaotong Univ.) | arXiv 2606.08514 (Jun 2026) | Video-As-Prompt weights, fine-tuned from Wan2.1-I2V-14B | YES, as claimed (checkpoint on HF `xcll/omnitryon_model`; small repo) | Garments + shoes + handbags in one pass |
| Eevee (AMAP-ML / Alibaba) | CVPR 2026 Findings, arXiv 2511.18957 | Wan2.1-VACE-14B + LoRA | YES (LoRA `JianhaoZeng/Eevee`) | Close-up, 1088x816 |
| CatV2TON | CVPR 2025 Workshop, arXiv 2501.11325 | EasyAnimateV4 (HunyuanDiT-based) DiT | Weights on HF (`zhengchong/CatV2TON`); GitHub repo returned 404 when fetched | CC BY-NC-ND 4.0 on HF |
| ViViD (Alibaba) | arXiv 2405.11794 (2024) | SD image-variations + AnimateDiff mm_sd_v15_v2 | YES | Apache-2.0 |
| SwiftTry (VinAI) | AAAI 2025 | SD1.5 + AnimateDiff | YES (HF `NMHung/SwiftTry`) | BSD-3-Clause |
| 3DV-TON (Alibaba DAMO) | ACM MM 2025 | SD + motion module | PARTIAL (the textured-3D guidance code is not released) | |
| TripVVT (Nanjing Univ.) | ECCV 2026 | Wan2.1-Fun-14B-Control, built on MagicTryOn's backbone | NO (only the dataset is released) | |
| InstructVVT | arXiv 2608.14070 (Aug 2026) | Wan-family DiT + Qwen3-VL-8B | NO | |
| DreamVVT (ByteDance + Tsinghua) | arXiv 2508.02807 (Aug 2025) | Seedream keyframes + an unnamed I2V model | NO (repo holds only README/figures) | Claims shoes |
| Dress&Dance (UIUC + SpreeAI) | arXiv 2508.21070 (Aug 2025) | DiT video diffusion + CondNet | NO | Top + bottom in one pass |
| Virtual Fitting Room (UIUC + SpreeAI) | NeurIPS 2025 | Built on Dress&Dance | NO | Minute-long videos |
| Vanast (Seoul National Univ.) | arXiv 2604.04934 (2026) | Wan T2V DiT (frozen) | Not stated | Image-to-video, not video-to-video |
| VITON-DiT | arXiv 2405.18326 (2024) | OpenSora ST-DiT | NO (only the VFID metric code is released) | |
| FlowVVTON (SJTU) | arXiv 2608.30450 (Aug 2026) | SD1.5-based UNet inflated to video | No release statement | Mask-free |
| LiveVVT | arXiv 2608.26714 (Aug 2026) | Distilled from a "bidirectional" VVT prior | NO code link | Real-time streaming |
| BooM-VVT | ACM MM 2026, arXiv 2609.04120 | Keyframe-driven, backbone not stated | NO code link (project page only) | Mask-free |
| iTryOn | arXiv 2605.21431 | not investigated | unknown | |
| Tunnel Try-on | ACM MM 2024 | — | NO | |
| GPD-VVTO | ACM MM 2024 | — | NO | |
| Fashion-VDM (Google) | SIGGRAPH Asia 2024 | — | NO | |
| Dynamic Pose Interaction (DPIDM) | CVPR 2025 | — | NO | |
| ClothFormer | CVPR 2022 | — | Code link exists; contents not checked | Old, low-res |
| WildVidFit | ECCV 2024 | Image-based controlled diffusion | No code found | |
| Any2AnyTryon | ICCV 2025 | DiT, image-only | Image only | Not video |
| OmniVTON / OmniVTON++ | ICCV 2025 / 2026 | Training-free | Image only | Not video |
| "VividVTON" | — | — | No model by this name found | Probably a confusion with ViViD |

### Cited Findings
- MagicTryOn news: "2026/04/19: We have updated the MagicTryOn-Trubo [sic]" (HF `LuckyLiGY/MagicTryOn-Turbo`). "2025/12/26: We have updated the MagicTryOn-1.3B" (HF `LuckyLiGY/MagicTryOn-1.3B`). Code was released 2025/06/09 and the paper posted 2025/05/27. All To-Do items are ticked, including the 1.3B weights and Turbo. — [MagicTryOn README](https://raw.githubusercontent.com/vivoCameraResearch/Magic-TryOn/main/README.md); [MagicTryOn GitHub](https://github.com/vivoCameraResearch/Magic-TryOn)
- MagicTryOn-Turbo runs via `turbo_inference/bidirectional_inference_vivid.py` with `configs/wan_bidirectional_dmd_from_scratch.yaml`. This is a bidirectional DMD (distribution-matching distillation) config. The README gives no speed or resolution figures for Turbo. — [MagicTryOn README](https://raw.githubusercontent.com/vivoCameraResearch/Magic-TryOn/main/README.md)
- MagicTryOn's paper says it starts from Wan2.1-Fun-14B-Control weights, which were fine-tuned from Wan2.1-I2V-14B. — [MagicTryOn arXiv 2505.21325v2](https://arxiv.org/html/2505.21325v2)
- The HF card for the 14B model lists "16B params, BF16, Safetensors". The 1.3B card lists "2B params", has an empty README, and has a config.json that does not load. — [HF LuckyLiGY/MagicTryOn](https://huggingface.co/LuckyLiGY/MagicTryOn); [HF LuckyLiGY/MagicTryOn-1.3B](https://huggingface.co/LuckyLiGY/MagicTryOn-1.3B)
- OmniTryOn's abstract says code, model and data are publicly released at github.com/xcltql666/OminTryOn (spelled "OminTryOn"). — [OmniTryOn arXiv 2606.08514](https://arxiv.org/html/2606.08514)
- The OmniTryOn repo exists (public, about 13 stars, 5 commits). The README says "We release the checkpoints of the OmniTryOn model" (dated "2025.06", probably a typo for 2026). Checkpoints are at HF `xcll/omnitryon_model` and the benchmark at `xcll/Try-Any-Bench`. Inference goes through a DiffSynth-Studio script, `Video-As-Prompt-Wan2.1-14B.py`. No license or dependency list is given. — [OmniTryOn GitHub](https://github.com/xcltql666/OminTryOn)
- Eevee: code is on GitHub at AMAP-ML/Eevee. The LoRA (`step-3000.safetensors`) and the dataset are on HF `JianhaoZeng/Eevee`. The base Wan2.1-VACE-14B is downloaded separately. — [Eevee GitHub](https://github.com/AMAP-ML/Eevee)
- CatV2TON: the HF repo `zhengchong/CatV2TON` has a cc-by-nc-nd-4.0 license, about 1,752 downloads a month, an empty README, and one Space using it. — [HF zhengchong/CatV2TON](https://huggingface.co/zhengchong/CatV2TON). The GitHub URL github.com/Zheng-Chong/CatV2TON returned HTTP 404 when fetched in Dec 2026 (WebFetch result). A separate HF repo, `zhengchong/CatV2TON-V2`, also exists. — [search result](https://huggingface.co/zhengchong/CatV2TON-V2)
- ViViD: inference code (`vivid.py`) and weights are released under Apache-2.0. It needs agnostic masks, cloth masks and DensePose videos as inputs. — [ViViD GitHub](https://github.com/alibaba-yuanjing-aigclab/ViViD)
- SwiftTry: `inference.py` and weights are released on HF `NMHung/SwiftTry` under BSD-3-Clause. The TikTokDress dataset (817 videos) is research/education only. — [SwiftTry GitHub](https://github.com/VinAIResearch/SwiftTry); [SwiftTry project](https://swift-try.github.io)
- 3DV-TON: the repo's to-do list says the image try-on model integration is pending and the textured 3D guidance pipeline code is not released. It needs GVHMR for pose. — [3DV-TON GitHub](https://github.com/2y7c3/3DV-TON) (via search snippet)
- TripVVT README: "Training code, inference code, model weights, and checkpoints are not included in the current public release." Only the TripVVT-10K dataset is out (CC BY-NC 4.0). — [TripVVT GitHub](https://github.com/ShaoDingBao/TripVVT)
- InstructVVT: "any public release will be reviewed against the applicable code, data, model, and asset licenses". No release. — [InstructVVT arXiv 2608.14070](https://arxiv.org/html/2608.14070)
- The DreamVVT GitHub repo shows only `figs/`, `.DS_Store` and `README.md`. There is no code and no weights. — [DreamVVT GitHub](https://github.com/Virtu-Lab/DreamVVT)
- Dress&Dance and Virtual Fitting Room link only to project pages and make no code release statement. — [Dress&Dance arXiv](https://arxiv.org/html/2508.21070v1); [VFR arXiv](https://arxiv.org/html/2509.04450v1)
- VITON-DiT links only a project page and a GitHub repo for its VFID metric. — [VITON-DiT arXiv](https://arxiv.org/html/2405.18326v2)
- The awesome-virtual-try-on list marks Tunnel Try-on, GPD-VVTO, Fashion-VDM, DPIDM (CVPR 2025) and Virtual Fitting Room as "paper only". It lists ClothFormer with a code link (github.com/luxiangju-PersonAI/ClothFormer). — [awesome-virtual-try-on](https://github.com/minar09/awesome-virtual-try-on)
- LiveVVT's abstract page has no code or project link. — [LiveVVT arXiv](https://arxiv.org/abs/2608.26714). BooM-VVT has only a project page, boomvvt.github.io/boomvvt, with no repo link. — [BooM-VVT arXiv](https://arxiv.org/abs/2609.04120)
- FlowVVTON makes no code or weights release statement. — [FlowVVTON arXiv](https://arxiv.org/html/2608.30450)
- OmniVTON is image-based and training-free (ICCV 2025), with code at Jerome-Young/OmniVTON. OmniVTON++ adds multi-garment and multi-human support. No video support is mentioned. — [search: OmniVTON](https://arxiv.org/html/2507.15037v1)
- Any2AnyTryon is an image-based, mask-free DiT try-on framework. I found no evidence of video support. — [Any2AnyTryon arXiv](https://arxiv.org/html/2501.15891v2)
- WildVidFit (ECCV 2024, Sun Yat-sen/Oxford) uses image-based controlled diffusion. No official code repo was found. — [WildVidFit arXiv](https://arxiv.org/abs/2407.10625v1)
- A third-party page describes "Bernini (ByteDance)" as a 14B Wan2.2-based general video editing framework released under Apache 2.0 in June 2026 that can do garment swaps. This is unverified against a primary source and is not a dedicated try-on model. — [morphic.com listing](https://morphic.com/resources/models/bernini)
- Closed models used for context in papers: Kling 1.6 Try-On + Kling Video, and Kling O3. — [InstructVVT](https://arxiv.org/html/2608.14070); [Dress&Dance](https://arxiv.org/html/2508.21070v1)

### Inferences
- Among open models released in the last year, MagicTryOn (all three sizes), OmniTryOn and Eevee are the only Wan-class (14B DiT) dedicated VVT models with downloadable weights. Every other 2026 state-of-the-art claim (TripVVT, InstructVVT, DreamVVT, LiveVVT, BooM-VVT) is paper-only.
- OmniTryOn's repo is very new and thin (5 commits, no license, no dependency list). Expect integration friction.
- The 1.3B and Turbo HF cards have almost no documentation, so runtime specs for them must be measured.

### Gaps
- Could not confirm the CatV2TON GitHub location in Dec 2026. The repo returned 404; it may have moved or been made private.
- Did not verify the contents of the ClothFormer repo, the 3DV-TON HF checkpoint files, or the iTryOn paper's release status.
- No primary source was found for any open Wan2.2, HunyuanVideo, CogVideoX or LTX-Video based dedicated VVT model. The search found none, but absence is not proven.
- Whether "UniVideo" (an instruction-based baseline in InstructVVT) has open weights was not checked.

## 2. Garment categories: upper / lower / dress / full outfit in one pass / shoes?

### Takeaway
Most open VVT models do one garment region per pass (upper, lower or dress) through a garment-specific agnostic mask. Among open-weight models, only OmniTryOn claims several items (garments + shoes + handbags) in one pass. DreamVVT claims full outfits including shoes and socks, but it is not released. Dress&Dance and Vanast do top + bottom together, but neither is released.

### Cited Findings
- MagicTryOn: separate scripts for upper and lower (`predict_video_tryon_up.py` / `_low.py`). Dresses appear only in the custom-mask instructions ("if extract the mask for lower_body or dresses, please modify line 65"). It was trained on VITON-HD, DressCode and ViViD. Shoes and full outfit are not mentioned. — [MagicTryOn GitHub](https://github.com/vivoCameraResearch/Magic-TryOn); [HF card](https://huggingface.co/LuckyLiGY/MagicTryOn)
- OmniTryOn supports "garments (upper and lower), handbags, shoes, and facial identity" and claims "simultaneous transfer of multiple wearables (e.g., garments, handbags, shoes) in a single inference pass". A First Frame Wearable Cache scales to a variable number of items. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- DreamVVT project page: it handles "complete outfits—including tops, bottoms, skirts, shoes, socks, and more". It can "automatically generate and match appropriate bottoms and footwear to complete the outfit" when only a top is uploaded. — [DreamVVT project](https://virtu-lab.github.io/). The paper itself does not list categories or discuss multi-garment. — [DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)
- Dress&Dance: tops, bottoms and one-piece garments, with simultaneous top + bottom in one pass. Shoes are not a try-on category; the user's own "bag and shoes" are kept. — [Dress&Dance arXiv](https://arxiv.org/html/2508.21070v1)
- Vanast transfers upper and lower garments simultaneously, zero-shot, and mentions hats. Shoes are not mentioned. Input is a single human image plus a pose video, not a source video. — [Vanast arXiv](https://arxiv.org/html/2604.04934v2)
- CatV2TON: upper, lower and dress, with 60 test videos per category in ViViD-S. — [CatV2TON arXiv](https://arxiv.org/html/2501.11325v1)
- Eevee: upper-body (4,492 train / 500 test pairs), lower-body (2,308 / 250) and dresses (1,564 / 250). — [Eevee arXiv](https://arxiv.org/html/2511.18957v2)
- TripVVT: upper, lower and full-body, about 30 clothing types. Shoes are not mentioned. — [TripVVT arXiv](https://arxiv.org/html/2604.27958)
- InstructVVT: its mask check covers upper-body, lower-body and dress garments. Shoes and full outfits are not mentioned. — [InstructVVT](https://arxiv.org/html/2608.14070)
- ViViD: upper and lower demo configs. — [ViViD GitHub](https://github.com/alibaba-yuanjing-aigclab/ViViD)
- Virtual Fitting Room uses one target garment per experiment (pants, skirts or dresses). — [VFR arXiv](https://arxiv.org/html/2509.04450v1)
- Image-only footwear work exists but is not video: ShoeFit (NeurIPS 2025, dual-image-stream DiT, no code link) and ARShoe (ACM MM 2021, AR). — [awesome-virtual-try-on](https://github.com/minar09/awesome-virtual-try-on)
- Searching for video footwear try-on found no dedicated video shoe model. DreamVVT was the only VVT paper the search found that explicitly mentions shoes. — [search result: DreamVVT project](https://virtu-lab.github.io/)

### Inferences
- For a top + bottom + shoes outfit in one pass with open weights, OmniTryOn is the only candidate found. Its shoe quality is not reported separately in the parts of the paper I could read.
- MagicTryOn needs one pass per region (top, then bottom), and every pass re-diffuses the masked region. Shoes would need a custom feet mask that it was not trained for.

### Gaps
- OmniTryOn's per-category scores (shoes vs garments) were not visible beyond a "garment-only" subset. Its footwear failure modes are unknown.
- Whether MagicTryOn V2 (planned per issue #23) adds new categories is unknown.

## 3. Garment fidelity (logos, stripes, text, exact colours) and reported weaknesses

### Takeaway
Every model has documented fidelity problems. MagicTryOn keeps simple text and logos better than earlier models, but it has known failures on shorts ("missing legs") and dresses ("split legs"). Later papers report that it often loses patterns and sometimes fails to replace the garment. Mask-based methods also go wrong when the mask shape does not match the new garment (for example, sleeve length).

### Cited Findings
- MagicTryOn Appendix D reports better keeping of plain text (a "POLO" example) and mixed text-and-graphic prints (a "THE NORTH FACE" logo with graphic) than baselines. — [MagicTryOn arXiv](https://arxiv.org/html/2505.21325v2)
- MagicTryOn issue #23 (Aug 2025): with shorts the model "didn't form the human legs as expected", and dresses gave "split legs". The maintainer confirmed "missing legs for shorts and split-leg artifacts for dresses", attributed them mainly to "mask-guided conditioning", and promised 1.3B, Turbo and V2 for Oct–Nov 2025. — [Issue #23](https://github.com/vivoCameraResearch/Magic-TryOn/issues/23)
- Other MagicTryOn issue titles: #4 "The generated results are not ideal" and #29 "Bad results using default inference script" (still open). — [MagicTryOn issues](https://github.com/vivoCameraResearch/Magic-TryOn/issues?q=is%3Aissue)
- Eevee: "ViViD and MagicTryOn often fail to preserve the input garment's patterns". Plain VACE "tends to paste the garment onto the target area" and sometimes gives solid white clothing or leaves out body parts. Low-res datasets cause blurry outputs that lose detail. VFID and VBench do not measure fidelity to the garment. — [Eevee arXiv](https://arxiv.org/html/2511.18957v2)
- InstructVVT: MagicTryOn's low MLLM-Reward on ViViD-S (0.5199, lowest of the open baselines) is attributed to "severe target-clothing replacement failures", meaning the garment sometimes is not replaced at all. — [InstructVVT](https://arxiv.org/html/2608.14070)
- TripVVT: mask-based methods fail when the garment mask is wrong, "failing to reproduce sleeve length and introducing artifacts". Studio-trained baselines distort in the wild. Kling replaces outfits, but its texture and style differ noticeably from the reference. — [TripVVT arXiv](https://arxiv.org/html/2604.27958)
- DreamVVT human evaluation on Wild-TryOnBench (0–5 scale), garment preservation: CatV2TON 1.30, MagicTryOn 1.19, GPT-4o+VACE 2.67, DreamVVT 3.41. — [DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)
- CatV2TON names limits in clarity at 832x624 and clothing-motion artifacts. — [CatV2TON arXiv](https://arxiv.org/html/2501.11325v1)
- ViViD README: "the shape and size of the agnostic area may affect the try-on results". — [ViViD GitHub](https://github.com/alibaba-yuanjing-aigclab/ViViD)
- OmniTryOn's training data used MagicTryOn as a teacher. The paper notes residual MagicTryOn artifacts that had to be filtered by hand. Training data is small: 1,243 train and 217 test e-commerce videos. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)

### Inferences
- Lower-body items that change leg exposure (long trousers to shorts, trousers to a dress) are the weak point for MagicTryOn-style mask conditioning. The mask comes from the person's original clothes, not the new garment's shape.
- In-the-wild phone videos are out of distribution for models trained on ViViD's studio e-commerce clips. Human-rated garment preservation for CatV2TON and MagicTryOn in the wild is very low (about 1.2–1.3 out of 5 in DreamVVT's study).

### Gaps
- No systematic numbers were found for stripes, fine text or exact colour (for example, a colour-difference metric) for any model. Evidence is qualitative.
- No independent fidelity evaluation of MagicTryOn-1.3B or Turbo against the 14B model was found.

## 4. Temporal consistency and turning around (back views)

### Takeaway
Back views are a known blind spot. ViViD-S, the standard benchmark, filters out back-facing frames because the garment image only shows the front. Only DreamVVT (keyframes, "360-degree rotations") and Virtual Fitting Room (a 360° anchor video) tackle turning directly, and neither is released. Open models keep clips consistent by overlapping or chaining clips.

### Cited Findings
- CatV2TON/ViViD-S: back-facing frames are filtered because back-view garment information is usually missing. CatV2TON handles long videos with overlapping clips (the last k frames of one clip prompt the next) plus Adaptive Clip Normalization (AdaCN) to reduce colour mismatch and flicker. — [CatV2TON arXiv](https://arxiv.org/html/2501.11325v1)
- DreamVVT picks keyframes where motion changes most, scored against an A-pose anchor. "Two keyframes outperform one in turnaround scenes", with less blur and fewer artifacts. Long videos are extended by passing the last latent frame on to the next segment. The project page claims handling of "360-degree rotations" and runway walks. Human-rated temporal consistency: CatV2TON 1.08, MagicTryOn 1.88, GPT-4o+VACE 2.61, DreamVVT 3.32 (out of 5). — [DreamVVT arXiv](https://arxiv.org/html/2508.02807v1); [DreamVVT project](https://virtu-lab.github.io/)
- Virtual Fitting Room: a 360° "anchor video" of the subject in an A pose fixes whole-body appearance across segments. Without prefix conditioning, outputs show sudden changes or morphing. VBench subject consistency is 94.06 and background consistency 96.53 for 30 s videos. — [VFR arXiv](https://arxiv.org/html/2509.04450v1)
- MagicTryOn does not mention back views or turning. Large motion was tested on two Pexels dance videos without repaint post-processing. — [MagicTryOn arXiv](https://arxiv.org/html/2505.21325v2)
- BooM-VVT: prior keyframe-driven methods are limited by "coarse keyframe sampling and scarce multi-view data". It introduces the OmniView multi-view try-on dataset. — [BooM-VVT arXiv](https://arxiv.org/abs/2609.04120)
- VITON-DiT uses Interpolated Auto-Regressive generation for long videos of about 20 s. IAR improves VFID(I3D) from 3.899 to 3.674 over plain auto-regression. — [VITON-DiT arXiv](https://arxiv.org/html/2405.18326v2)
- SwiftTry ShiftCaching: chunks of N=8 frames, shifted by 4 between steps, for consistency at lower cost. — [SwiftTry project](https://swift-try.github.io)
- DreamVVT's limitation: complex garment-interaction motions still fail often. — [DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)
- OmniTryOn: back views are not addressed in the text I could read. It mentions 96-frame long sequences in qualitative tests. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)

### Inferences
- With a single front garment photo, no open model has a principled way to render the back of a garment. A person turning around in a phone video will show made-up back details from any of the open models.

### Gaps
- No quantitative back-view or turning benchmark across open models was found.

## 5. Keeping the face, hands, background and the clothes NOT being changed (mask-based vs full regeneration)

### Takeaway
Mask-based models (MagicTryOn, CatV2TON, ViViD, Eevee) keep the background best. MagicTryOn has the best background L1/DINO scores of the open baselines on TripVVT-Bench. Coarse-mask or mask-free methods (TripVVT, BooM-VVT, FlowVVTON, InstructVVT) trade that for robustness. TripVVT explicitly documents changes to clothes outside the target region. Full-regeneration and instruction models (Kling O3, UniVideo) keep the source worst.

### Cited Findings
- MagicTryOn concatenates a clothing-agnostic mask latent with the agnostic video, pose latent and noise. A mask-aware loss focuses on garment regions. — [MagicTryOn arXiv](https://arxiv.org/html/2505.21325v2)
- Background on TripVVT-Bench (BG-L1 / BG-DINO, lower is better): MagicTryOn 0.0515 / 0.0036; ViViD 0.0691 / 0.0053; TripVVT 0.0852 / 0.0059; CatV2TON 0.1032 / 0.0109; Kling 1.6 0.1662 / 0.0064; Kling O3 0.2040 / 0.0094; UniVideo 0.2659 / 0.0091; InstructVVT 0.0468 / 0.0047. — [InstructVVT](https://arxiv.org/html/2608.14070)
- Kling O3 "tends to regenerate the video rather than make a localized clothing edit". UniVideo keeps the source poorly. — [InstructVVT](https://arxiv.org/html/2608.14070)
- TripVVT uses a whole-human mask, which "strictly constrain[s] the editing area to the subject". Limitation: it "sometimes alters clothing outside the intended region"; in one example a backpack disappears and the skirt and boots change. It is weaker than mask-based methods on ViViD-S background metrics. — [TripVVT arXiv](https://arxiv.org/html/2604.27958)
- DreamVVT's agnostic mask is the person's bounding box plus a dilated pose skeleton. Its stated limitation is that masks are large and can cover foreground objects and scene content. — [DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)
- MagicTryOn: agnostic regions such as arms and hands lack structural cues but are still generated (regenerated, not copied). — [MagicTryOn arXiv](https://arxiv.org/html/2505.21325v2)
- FlowVVTON is mask-free (no parsing masks or keypoints) and has no dedicated mechanism for keeping untouched regions. — [FlowVVTON arXiv](https://arxiv.org/html/2608.30450)
- OmniTryOn includes "facial identity" as a transferable item, and its data pipeline used a face-swapper. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- Eevee pads close-up masks by 31 pixels to reduce boundary errors. — [Eevee arXiv](https://arxiv.org/html/2511.18957v2)

### Inferences
- Running MagicTryOn twice (top, then bottom) re-diffuses both regions. Hands and arms inside each agnostic mask are regenerated each pass, so drift in hands and skin can build up. Background outside the mask stays close to the source.
- A single-pass multi-item model (OmniTryOn) avoids that build-up. However, the paper text I could read does not show how well it keeps unchanged regions when only some items are swapped.

### Gaps
- No face-identity metric (for example, ArcFace similarity) was found for MagicTryOn, CatV2TON or OmniTryOn.
- Whether any open model pastes back pixels outside the mask after generation is not stated in the sources.

## 6. Resolution, length, fps, VRAM, runtime per clip, acceleration

### Takeaway
Hard numbers are scarce. The maintainer's MagicTryOn-14B benchmark is 384x512, 64 frames, 20 steps: 51 GB VRAM and 41.9 s without offload, or 6 GB and 245.8 s with sequential CPU offload. OmniTryOn reports about 186 s per TryAny-Bench clip vs 356 s for MagicTryOn (GPU not stated). Highest open resolution is Eevee at 1088x816 (49 frames). Closed and unreleased models go further: Dress&Dance 1152x720 at 24 fps for 5 s; Virtual Fitting Room minute-scale but 1–2 h per 30 s.

### Cited Findings
- MagicTryOn-14B, maintainer (issue #14, Aug 2025):
  - Video at 384x512, 64 frames, 20 steps, CFG 3.0: 51 GB VRAM and 41.900 s without offload; 6 GB and 245.797 s with `sequential_cpu_offload`.
  - Image at 1312x1552 on one H800: 52.96 GB and 70 s; 5.7 GB and 130 s with offload.
  - For faster inference the maintainer pointed to the 1.3B and distilled versions. — [Issue #14](https://github.com/vivoCameraResearch/Magic-TryOn/issues/14)
- MagicTryOn maintainer (issue #1, Jun 2025): image try-on "within 10 GB". Video on ViViD with 65 frames is "around 20 GB". For custom videos it depends on resolution and frame count. This conflicts with the 51 GB figure in issue #14; the issue #1 figure probably assumes some offload or a lower resolution, which is not stated. — [Issue #1](https://github.com/vivoCameraResearch/Magic-TryOn/issues/1)
- MagicTryOn training: 49 frames per sample, stage 2 at random 512–1024 resolution, ViViD videos at 624x832. Inference uses 20 steps. The paper's limitation says it "requires at least 10 denoising steps" and proposes distillation. — [MagicTryOn arXiv](https://arxiv.org/html/2505.21325v2)
- Open MagicTryOn issues ask about speed and real-time use: #22 "video processing speed", #24 "when will real-time processing be updated", and #26 whether "the 100x speedup method for Wan2.1-I2V-14B" was applied to the new model. — [MagicTryOn issues](https://github.com/vivoCameraResearch/Magic-TryOn/issues?q=is%3Aissue)
- OmniTryOn: 49-frame training clips. Average inference about 186 s on TryAny-Bench vs MagicTryOn 356 s, VACE 217 s, ViViD 216 s, CatV2TON 220 s and VAP 186 s. Trained on 8x H200. Inference GPU, VRAM and resolution are not stated in the visible text. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- Eevee: 1088x816 and 832x624, 49 input and 49 output frames, 50 inference steps. No inference time is given. — [Eevee arXiv](https://arxiv.org/html/2511.18957v2)
- CatV2TON training stages: 256x192 at 72 frames, 512x384 at 48 frames, then 832x624 at 32 frames. Longer videos use overlapping clips. — [CatV2TON arXiv](https://arxiv.org/html/2501.11325v1)
- InstructVVT evaluates at 832x624 with 61 frames (ViViD-S) and 832x480 with 49 frames (TripVVT-Bench). — [InstructVVT](https://arxiv.org/html/2608.14070)
- TripVVT-10K source clips are 720x1280, subsampled to 121 frames. Training ran up to 960x544 and 832x624 with 49-frame clips. — [TripVVT arXiv](https://arxiv.org/html/2604.27958)
- DreamVVT: 50 Euler steps, CFG 2.5, and three samples per keyframe with the best kept. Claims "arbitrary resolution, frame rate". No timing given. — [DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)
- Dress&Dance: 1152x720, 5 s / 121 frames, generated at 8 fps and refined to 24 fps. — [Dress&Dance arXiv](https://arxiv.org/html/2508.21070v1)
- Virtual Fitting Room: 720x1152, minute-scale length; "1∼2 hours" for a 30 s video. — [VFR arXiv](https://arxiv.org/html/2509.04450v1)
- VITON-DiT: 192x256 with 36 frames, or 384x512 with 16 frames. — [VITON-DiT arXiv](https://arxiv.org/html/2405.18326v2)
- FlowVVTON: trained at 384x512 with 16-frame clips. Inference uses 24-frame windows with 4-frame overlap, DDIM 25 steps, on one A6000. — [FlowVVTON arXiv](https://arxiv.org/html/2608.30450)
- Fashion-VDM: up to 64 frames at 512px in one pass. — [Fashion-VDM arXiv](https://arxiv.org/abs/2411.00225) (via search summary)
- LiveVVT: a streaming model distilled from bidirectional priors. Claims about 26x lower latency and 11x higher throughput than similar-size models. No absolute fps, GPU or resolution is given. — [LiveVVT arXiv](https://arxiv.org/abs/2608.26714)
- MagicTryOn-Turbo uses a bidirectional DMD distillation config. No published speed. — [MagicTryOn README](https://raw.githubusercontent.com/vivoCameraResearch/Magic-TryOn/main/README.md)

### Inferences
- Scaling MagicTryOn-14B from 384x512x64 frames to 624x832x81 frames (about 3.3x more tokens) suggests that one pass without offload needs well over 51 GB. It is likely still under 80 GB with BF16. This is an estimate, not a measurement. Runtime per pass would be several minutes on an H100-class GPU, and attention cost grows faster than linearly with token count.
- OmniTryOn being roughly 2x faster per clip than MagicTryOn on the same benchmark, and doing all items in one pass, means a full outfit could cost about the time of one MagicTryOn pass instead of two or three. This assumes the times were measured on the same GPU, which the paper text I read does not confirm.

### Gaps
- No published runtime or VRAM for MagicTryOn-1.3B or MagicTryOn-Turbo.
- No published H100 timings for any open VVT model at 624x832 with 81 frames.
- No TeaCache or similar caching integration is documented for any dedicated VVT model, apart from the open issue #26 request on MagicTryOn.

## 7. Licenses

### Takeaway
Almost all modern open VVT weights are non-commercial (CC BY-NC-SA / NC / NC-ND). Only the older UNet models are permissive: ViViD (Apache-2.0) and SwiftTry (BSD-3). For an academic project, all the open ones are usable.

### Cited Findings
- MagicTryOn: "All the materials, including code, checkpoints, and demo, are made available under the Creative Commons BY-NC-SA 4.0 license." — [MagicTryOn README](https://raw.githubusercontent.com/vivoCameraResearch/Magic-TryOn/main/README.md). The badge links to an Apache 2.0 page, which is inconsistent. — [MagicTryOn GitHub](https://github.com/vivoCameraResearch/Magic-TryOn). The HF 1.3B card says CC-BY-NC-4.0. — [HF 1.3B](https://huggingface.co/LuckyLiGY/MagicTryOn-1.3B)
- CatV2TON HF weights: cc-by-nc-nd-4.0. — [HF CatV2TON](https://huggingface.co/zhengchong/CatV2TON)
- ViViD: Apache-2.0. — [ViViD GitHub](https://github.com/alibaba-yuanjing-aigclab/ViViD)
- SwiftTry code: BSD-3-Clause. The TikTokDress data is research/education only. — [SwiftTry GitHub](https://github.com/VinAIResearch/SwiftTry)
- OmniTryOn: no license stated. — [OmniTryOn GitHub](https://github.com/xcltql666/OminTryOn). Eevee: no license stated. — [Eevee GitHub](https://github.com/AMAP-ML/Eevee)
- TripVVT-10K dataset: CC BY-NC 4.0. — [TripVVT GitHub](https://github.com/ShaoDingBao/TripVVT)
- The OmniVTON Gitee mirror shows a CC BY-NC 4.0 badge. — [search: OmniVTON](https://gitee.com/nnn/OmniVTON)

### Inferences
- With no license stated, OmniTryOn is by default all-rights-reserved. Academic use is common practice, but strictly it should be confirmed with the authors.

### Gaps
- No license was found for 3DV-TON weights or the OmniTryOn checkpoint card.

## 8. Benchmark results (ViViD / VVT: VFID, SSIM, LPIPS) and head-to-head comparisons

### Takeaway
On the standard ViViD-S and VVT benchmarks, MagicTryOn leads the open models and ties DreamVVT on several metrics. Newer unreleased models (TripVVT, InstructVVT, DreamVVT) beat it on in-the-wild benchmarks. OmniTryOn beats MagicTryOn on its own multi-item benchmark (TryAny-Bench) but not on every public-benchmark metric. Numbers differ between papers because they use different subsets and settings (paired vs unpaired, 256-sample subsets), so compare within a table only.

### Cited Findings
- **ViViD-S, from MagicTryOn's paper.** Columns: VFID-I3D paired / VFID-ResNeXt paired / SSIM / LPIPS / VFID-I3D unpaired / VFID-ResNeXt unpaired.

  | Method | VFID-I3D p | VFID-ResNeXt p | SSIM | LPIPS | VFID-I3D u | VFID-ResNeXt u |
  |---|---|---|---|---|---|---|
  | MagicTryOn | 12.1988 | 0.2346 | 0.8841 | 0.0815 | 17.5710 | 0.5073 |
  | CatV2TON | 13.5962 | 0.2963 | 0.8727 | 0.0639 | 19.5131 | 0.5283 |
  | ViViD | 17.2924 | 0.6209 | 0.8029 | 0.1221 | 21.8032 | 0.8212 |
  | IDM-VTON (per frame) | 20.0812 | 0.3674 | 0.8227 | 0.1163 | 25.4972 | 0.7167 |
  | StableVITON | 34.2446 | 0.7735 | 0.8019 | 0.1338 | 36.8985 | 0.9064 |

  — [MagicTryOn arXiv](https://arxiv.org/html/2505.21325v2)
- **VVT dataset (paired).** Columns: VFID-I3D / VFID-ResNeXt / SSIM / LPIPS.
  - MagicTryOn: 1.991 / 0.0084 / 0.958 / 0.024
  - CatV2TON: 1.778 / 0.0103 / 0.900 / 0.039
  - ViViD: 3.793 / 0.0348 / 0.822 / 0.107
  - ClothFormer: 3.967 / 0.0505 / 0.921 / 0.081
  - MV-TON: 8.367 / 0.0972 / 0.853 / 0.233
  - FW-GAN: 8.019 / 0.1215 / 0.675 / 0.283

  — [MagicTryOn arXiv](https://arxiv.org/html/2505.21325v2)
- **VVT, from VITON-DiT's paper.** VITON-DiT: SSIM 0.896, LPIPS 0.080, VFID(I3D) 2.498, VFID(ResNeXt) 0.187. Tunnel Try-on: SSIM 0.913, LPIPS 0.054. — [VITON-DiT arXiv](https://arxiv.org/html/2405.18326v2)
- **ViViD-S, from DreamVVT's paper.** Columns: VFID-I paired / VFID-R paired / VFID-I unpaired / VFID-R unpaired / SSIM / LPIPS.
  - DreamVVT: 11.02 / 0.255 / 16.95 / 0.429 / 0.874 / 0.062
  - MagicTryOn: 12.20 / 0.235 / 17.57 / 0.507 / 0.884 / 0.082

  — [DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)
- **ViViD-S unpaired (VFID-I / VFID-R), from the TripVVT and InstructVVT papers.**
  - InstructVVT: 16.03 / 0.281
  - TripVVT: 16.44 / 0.332
  - DreamVVT: 16.95 / 0.429
  - MagicTryOn: 17.57 / 0.507
  - CatV2TON: 19.51 / 0.528
  - ViViD: 21.80 / 0.821
  - UniVideo: 23.70 / 1.214

  — [TripVVT arXiv](https://arxiv.org/html/2604.27958); [InstructVVT](https://arxiv.org/html/2608.14070)
- **TripVVT-Bench (in the wild).** Columns: VFID-I / VFID-R / SSIM / LPIPS.

  | Method | VFID-I | VFID-R | SSIM | LPIPS | Notes |
  |---|---|---|---|---|---|
  | InstructVVT | 12.86 | 0.140 | 0.874 | 0.0615 | 79.4% user preference |
  | TripVVT | 20.72 | 0.316 | 0.854 | 0.1053 | |
  | Kling 1.6 | 22.42 | 0.629 | 0.666 | 0.1353 | 13.6% user preference |
  | MagicTryOn | 22.92 | 0.550 | 0.864 | 0.1150 | 5.4% user preference |
  | ViViD | 26.76 | 0.708 | 0.832 | 0.1343 | |
  | Kling O3 | 32.09 | 2.413 | 0.728 | 0.1933 | |
  | CatV2TON | 34.23 | 3.327 | 0.785 | 0.2130 | |

  — [InstructVVT](https://arxiv.org/html/2608.14070). The TripVVT paper prints ViViD's LPIPS as 0.8393, the same as its SSIM, which is probably a typo. — [TripVVT arXiv](https://arxiv.org/html/2604.27958)
- **TryAny-Bench (multi-item).** Columns: VFID-I / VFID-R / SSIM / LPIPS / time.

  | Method | VFID-I | VFID-R | SSIM | LPIPS | Time |
  |---|---|---|---|---|---|
  | OmniTryOn | 14.704 | 0.235 | 0.821 | 0.144 | 186 s |
  | VACE | 17.975 | 1.653 | 0.801 | 0.173 | 217 s |
  | MagicTryOn | 18.256 | 0.654 | 0.820 | 0.162 | 356 s |
  | ViViD | 19.139 | 0.454 | 0.787 | 0.190 | 216 s |
  | CatV2TON | 24.141 | 2.172 | 0.793 | 0.201 | 220 s |
  | VAP | 41.767 | 5.763 | 0.651 | 0.419 | 186 s |

  - Garment-only subset: OmniTryOn SSIM 0.851 / LPIPS 0.117 vs MagicTryOn 0.858 / 0.118.
  - ViViD 256-sample subset: OmniTryOn VFID-I 10.64 vs MagicTryOn 9.49 (MagicTryOn better); OmniTryOn has the best SSIM 0.905 and LPIPS 0.092.
  - EEVEE subset: MagicTryOn better on VFID-I (10.82 vs 13.23) and SSIM (0.916 vs 0.878).
  - Gemini-judged VQA average: OmniTryOn 9.23, VACE 8.03, MagicTryOn 7.85, ViViD 6.82, CatV2TON 4.39.

  — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- **Eevee close-up benchmark (1088x816).** Columns: VFID-R paired / VFID-I paired / VGID paired / SSIM / LPIPS.
  - Eevee: 0.274 / 8.429 / 0.524 / 0.803 / 0.154
  - MagicTryOn: 0.607 / 8.714 / 0.519 / 0.807 / 0.163
  - VACE: 0.429 / 9.331 / 0.515 / 0.778 / 0.174
  - ViViD: 0.976 / 10.900 / 0.509 / 0.785 / 0.185
  - On full-shot, MagicTryOn had the best unpaired VFID-I and LPIPS.

  — [Eevee arXiv](https://arxiv.org/html/2511.18957v2)
- **TikTokDress, from FlowVVTON's paper.** Paired SSIM / LPIPS / VFID-I / VFID-R:
  - FlowVVTON: 0.905 / 0.072 / 29.94 / 0.71
  - SwiftTry: 0.877 / 0.090 / 31.31 / 4.30

  — [FlowVVTON arXiv](https://arxiv.org/html/2608.30450)
- **Dress&Dance vs closed pipelines (own captured set).**
  - Dress&Dance: PSNR 22.41, SSIM 0.9038
  - Kling Try-On + Kling Video 1.6: PSNR 17.33, SSIM 0.8651
  - Kling scores higher on GPT-graded motion (85.48 vs 80.35).

  — [Dress&Dance arXiv](https://arxiv.org/html/2508.21070v1)

### Inferences
- Among models you can actually download, MagicTryOn-14B is still the best all-round single-garment VVT on standard metrics and background preservation. Eevee is close and better on close-up garment consistency.
- OmniTryOn is the only downloadable model that beats MagicTryOn on a multi-item benchmark, about 1.9x faster on that benchmark.
- The best in-the-wild results (InstructVVT, TripVVT, DreamVVT) are not downloadable.

### Gaps
- No benchmark numbers were found for MagicTryOn-1.3B or Turbo, 3DV-TON (HR-VVT), GPD-VVTO, RealVVT or WildVidFit. These were not fetched; RealVVT is reportedly built on Stable Video Diffusion per a search snippet only.
- No Papers-with-Code style leaderboard for VVT was consulted. Cross-paper numbers are not directly comparable.
