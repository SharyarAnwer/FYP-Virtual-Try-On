# Shoe try-on, all-in-one outfit try-on, and first-frame-edit + propagation pipelines for video (state as of Dec 2026)

Scope note: web reading only, no weights downloaded. "Released" means the authors' page says weights are public; "not released / unknown" means I could not confirm. All licences are as stated on the page cited; where a licence was not found it is listed under Gaps.

## 1. Shoe / footwear try-on: which open models handle shoes, and how good is shoe-design fidelity?

### Takeaway
There is still no dedicated, open-weights shoe try-on model with published shoe-specific fidelity numbers. The only open models that explicitly cover shoes are general "try-on anything" models: OmniTry (images, FLUX.1-Fill based, one item per pass) and OmniTryOn (video, Wan2.1-14B based, checkpoints released Aug 2026). Neither reports per-category numbers for shoes, so logo, colour and sole fidelity have not been measured anywhere. Shoe-only papers (ShoeModel, ShoeFit) are image-only, and their code or weights are not confirmed as released.

### Cited Findings
**OmniTry (image, NeurIPS 2025, arXiv 2508.13632)**
- One mask-free framework for 12 wearable types in four groups: clothes (top, bottom, full body), **shoes**, jewellery and accessories. — [OmniTry arXiv](https://arxiv.org/html/2508.13632v1)
- Built on FLUX.1-Fill (an inpainting model run with an all-zero mask). Training has two stages: stage 1 learns where to place the item from unpaired portraits, stage 2 learns to keep the item's appearance from paired data. — [OmniTry arXiv](https://arxiv.org/html/2508.13632v1)
- Whole-set results: OmniTry scores M-DINO 0.6160, M-CLIP-I 0.8327, LPIPS 0.0542 and SSIM 0.9333. OmniGen scores 0.5435 / 0.7869 / 0.6703 / 0.5965, and VisualCloze scores 0.5292 / 0.7782 / 0.4471 / 0.6190. **The paper gives no shoe-only numbers**, only the whole set and a clothes subset. — [OmniTry arXiv](https://arxiv.org/html/2508.13632v1)
- On the clothes subset, Any2AnyTryon gets M-DINO 0.6747 and LPIPS 0.2089, against 0.6995 and 0.1021 for OmniTry. — [OmniTry arXiv](https://arxiv.org/html/2508.13632v1)
- Each training and test pair holds **one object**, and putting on several items at once is not evaluated. — [OmniTry arXiv](https://arxiv.org/html/2508.13632v1)
- Stated limits: it sometimes fails to keep the object consistent, especially when the object has to change shape a lot (bags are the example). It is also limited to object types present in the stage-1 data. — [OmniTry arXiv](https://arxiv.org/html/2508.13632v1)
- Code is Apache-2.0. It needs at least 28 GB of VRAM in bf16. There is a unified LoRA plus a clothes-only LoRA. Weights were released 2025-08-20. The base FLUX.1-Fill-dev is downloaded separately, and the repo does not state a licence for the weights. — [OmniTry GitHub](https://github.com/Kunbyte-AI/OmniTry)

**OmniTryOn (video, arXiv 2606.08514, v2 dated 4 Aug 2026, Xi'an Jiaotong Univ.)**
- Covers garments (tops and bottoms), handbags, **shoes** and face identity. Inputs are a reference video, a wearable image and a text prompt. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- Shoes are not discussed separately. They appear only in the supplementary visual examples (Figs. 7–9). — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- The repo exists at github.com/xcltql666/OminTryOn (spelled "Omin"). The README says "We release the checkpoints of the OmniTryOn model", with a Hugging Face link. No licence is stated. The setup instructions are only partly written (the dependency step is a placeholder). — [OmniTryOn GitHub](https://github.com/xcltql666/OminTryOn)

**Shoe-only papers (image)**
- ShoeModel (ECCV 2024, arXiv 2404.04833) generates a person wearing a user-supplied shoe in three stages: detect the area where the shoe goes, synthesise the leg pose, then generate the shoe-wearing image. The authors claim it keeps the shoe's appearance and generalises well across shoe types. It is an image method. — [ShoeModel arXiv](https://arxiv.org/abs/2404.04833)
- ShoeFit (NeurIPS 2025) is a dual-stream DiT with multi-view conditioning (3D RoPE) and "LayeredRefAttention" to reduce colour bleeding. It comes with the MVShoes dataset (7,305 triplets). The dataset is promised "upon acceptance". Code and weights are not mentioned, and the abstract gives no metrics. — [ShoeFit NeurIPS page](https://neurips.cc/virtual/2025/poster/116167)
- A general search for 2025 diffusion shoe try-on papers on arXiv found mostly garment-only work (DiffFit, DS-VTON, ITVTON, OmniVTON++). — [search results incl. OmniVTON++](https://arxiv.org/html/2602.14552)

**Edit-model try-on LoRAs**
- Qwen-Image-Edit-2509 is a 20B multi-image editor that takes up to 3 input images. There is an alpha "Fusion" LoRA for multi-reference try-on (dx8152/Qwen-Image-Edit-2509-Fusion). **No shoe-specific LoRA was found.** — [Qwen-Image-Edit-2509 card](https://huggingface.co/Qwen/Qwen-Image-Edit-2509); [DigitalOcean tutorial](https://www.digitalocean.com/community/tutorials/qwen-image-edit-clothing-try-on-application)
- fal's FLUX.2 [klein] 9B virtual try-on LoRA is Apache-2.0. It takes three inputs (person, top, bottom) and covers **tops and bottoms only, no shoes**. It runs at 28 steps, CFG 2.5, up to 1024 px. Its sample images were made with Nano Banana Pro, so they do not show this LoRA's own output. — [HF fal/flux-klein-9b-virtual-tryon-lora](https://huggingface.co/fal/flux-klein-9b-virtual-tryon-lora)

**Closed or commercial (context only)**
- Vendor pages say Google Try-On covers shoes, tops, bottoms and dresses. Several commercial tools (Elara, Clottr) claim top + bottom + shoes + accessories, but mostly for still images. — [Taku blog](https://taku.ai/blog/ai-powered-virtual-try-on-tools); [Elara](https://joinelara.com/blog/virtual-fitting-room); [Clottr](https://clottr.ai/virtual-try-on)

### Inferences
- In open models, shoes are a side category. No paper measures logo, colour or sole fidelity for shoes. A general multi-reference editor (FLUX.2 [dev]) that already gives good shoe results in practice is probably as good as anything in the literature, because no dedicated shoe model has published better evidence.
- OmniTry's weak spot (objects that must change shape a lot) applies to shoes in unusual poses, such as a foot in mid-stride or a sole facing the camera.

### Gaps
- No per-category shoe metrics exist for OmniTry, OmniTryOn or any open model. Fine shoe-design fidelity (logos, stitching, soles) has no published benchmark.
- Not checked in this session: Voost, IMAGDressing, CatVTON-FLUX, Step1X-Edit and FLUX.1 Kontext try-on LoRAs, and whether OOTDiffusion handles shoes.
- Code and weight status for ShoeModel and ShoeFit was not confirmed.
- Licence of the OmniTry weights: inherits FLUX.1-Fill-dev terms? Not stated on the GitHub page.

## 2. Multi-garment all-in-one try-on (top + bottom + shoes + accessories in one pass)

### Takeaway
For images, general multi-reference editors (FLUX.2 [dev] with up to 10 references, and Qwen-Image-Edit-2509/2511 with up to 3) are the practical all-in-one tools. Dedicated try-on models still mostly handle one item at a time (OmniTry) or top + bottom only (the FLUX.2 klein LoRA). For video, three systems claim several items: Vanast (CVPR 2026: top, bottom and accessories, no shoes), DreamVVT (lists shoes and socks, but no code or weights) and OmniTryOn (shoes, weights released). None reports results for top + bottom + shoes together.

### Cited Findings
- FLUX.2 [dev] can condition on up to 10 reference images. A DataCamp demo "capsule wardrobe" app feeds 2–10 clothing images (shirts, pants, jackets, shoes) and links each piece to a numbered reference in the prompt. The tutorial warns that good output often needs careful prompting, consistent reference images and post-filtering. It ran 4-bit FLUX.2-dev at about 512×384–768×512 on one A100. — [DataCamp FLUX.2 tutorial](https://www.datacamp.com/tutorial/flux2-tutorial)
- BFL's official fashion guide covers outfit changes, adding accessories and recolouring. It recommends hex colour codes and describing fabric details. — [BFL try-on guide](https://docs.bfl.ai/guides/usecases_editing_clothing_tryon)
- **No published community or academic numbers on how well shoes survive FLUX.2 multi-reference try-on** were found. — [search result summary, BFL/DataCamp](https://docs.bfl.ai/guides/usecases_editing_clothing_tryon)
- Qwen-Image-Edit-2509 accepts 1–3 reference images. Guidance suggests saying which image supplies which item ("Image 1 face, Image 2 outfit"). — [Qwen-Image-Edit-2509 card](https://huggingface.co/Qwen/Qwen-Image-Edit-2509); [DataCamp Qwen tutorial](https://datacamp.com/tutorial/qwen-image-edit-2509-tutorial)
- Any2AnyTryon (arXiv 2501.15891) treats try-on as conditional generation across several images on a DiT. The pages found do not confirm shoe or accessory support. The LoRA licence was not confirmed, and the gitee mirror says "Not specified". — [Any2AnyTryon arXiv](https://arxiv.org/html/2501.15891v2); [gitee mirror](https://gitee.com/wowai/Any2anyTryon)
- OmniVTON++ (arXiv 2602.14552) is training-free and supports multi-garment and multi-person try-on (images). — [OmniVTON++ arXiv](https://arxiv.org/html/2602.14552)
- **Vanast (CVPR 2026, SNU, arXiv 2604.04934)** generates a video from one person image, **one or more garment images** and a pose video (DWPose), in a single stage on a frozen Wan backbone (version and size not stated). Upper and lower garments and accessories such as hats are supported. **Shoes are not mentioned.** — [Vanast arXiv](https://arxiv.org/html/2604.04934v2)
- Vanast vs the best two-stage baseline (OmniTry image try-on, then DisPose animation) on its Internet set: L1 0.0719 vs 0.0968, PSNR 17.95 vs 15.46, LPIPS 0.2370 vs 0.3151, FID 91.05 vs 111.08, VFID 0.39 vs 0.97. SSIM is worse (0.7550 vs 0.7775). Test sets are small (80 Internet clips, 50 ViViD clips). Release status and licence are not stated (project page hyunsoocha.github.io/vanast only). — [Vanast arXiv](https://arxiv.org/html/2604.04934v2)
- Vanast's motivation states plainly that two-stage pipelines (image try-on then animation) "often result in identity drift, garment distortion, and front-back inconsistency". — [Vanast arXiv](https://arxiv.org/abs/2604.04934)
- **DreamVVT (ByteDance, arXiv 2508.02807)** samples keyframes, dresses them with a multi-frame try-on model plus a VLM, and then propagates with a LoRA-adapted pretrained video model guided by skeletons and motion descriptions. The project page lists tops, bottoms, skirts, **shoes and socks**, claims "360-degree rotations", and says it can generate matching bottoms and shoes when only a top is given. **The GitHub repo holds only a README and figures, with no code or weights.** — [DreamVVT arXiv](https://arxiv.org/abs/2508.02807); [DreamVVT project](https://virtu-lab.github.io/); [DreamVVT GitHub](https://github.com/Virtu-Lab/DreamVVT)
- OmniTryOn claims it "transfers diverse wearable objects onto a person in a single inference pass". However, its stated input is "a wearable object image" plus the video, so it is unclear whether several items can go into one pass. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- Commercial context: CamClo advertises a "full-outfit mode" for top + bottom in one generation, with video made by animating the still image. Vendor claims, unverified. — [CamClo](https://camclo3d.com/products/virtual-try-on)

### Inferences
- For images, an all-in-one try-on of top + bottom + shoes is best done with a general multi-reference editor (FLUX.2 [dev]) rather than a dedicated try-on model. This is consistent with the user's own good FLUX.2 results.
- For video, no released open model is shown to do top + bottom + shoes in one pass. The practical routes are (a) dress one keyframe with FLUX.2 and propagate it (the DreamVVT and OIE style), or (b) chain single-item video try-on passes (e.g. OmniTryOn once per item), with quality loss building up at each pass.

### Gaps
- Not checked: DreamO, OmniGen2, UNO, Qwen-Image-Edit-2511 and FLUX.2 [klein] multi-reference quality for shoes.
- Whether OmniTryOn takes several wearables in one pass; would need its HF card or code.
- Vanast code and weight release status.

## 3. First-frame (or keyframe) edit then propagate: what exists and how it handles turning, feet, flicker and preservation

### Takeaway
"Edit the first frame with an image model, then propagate with a Wan-based video model" is now the standard recipe in research. Examples are OIE (FiTDiT first frame + Wan2.1-I2V-14B LoRA), TripVVT's data pipeline (Nano Banana first frame + Wan-Animate masked inpainting with pose), DreamVVT (keyframes + LoRA video model) and FFP-300K (a general first-frame propagation model on Wan2.1 Fun-Control). The approaches that restrict regeneration with a **person or garment mask plus a pose sequence** (Wan-Animate replacement, VACE masked swap, TripVVT, MagicTryOn-style) are the ones that keep background and face intact. Instruction-style video editors with no mask regenerate freely and can change regions that should stay untouched. No paper reports a front-to-back turning metric. The main weakness everywhere is the back view: when the person turns, the back of the outfit is invented, because the first frame only shows the front.

### Cited Findings
**First-frame-guided try-on**
- OIE ("Once is Enough", Fudan/Tencent Youtu, arXiv 2510.07654, Oct 2025) works in four steps: (1) dress the first frame with the image try-on model FiTDiT; (2) encode that frame with Wan's image encoder and the pose video with Wan's VAE; (3) a light 3D-conv encoder adds features that ignore the clothing, to keep the background; (4) a LoRA on the Wan2.1-I2V-14B-720P DiT spreads the edit to the other frames. Only 0.08B parameters are trained on a 14.29B base. — [OIE arXiv](https://arxiv.org/html/2510.07654v1)
- OIE on ViViD (paired): VFID 9.40 vs MagicTryOn 12.20 and CatV2TON 13.60. SSIM 0.8466 vs MagicTryOn 0.8841, LPIPS 0.0774 vs CatV2TON 0.0639. Unpaired VFID 17.08 vs MagicTryOn 17.57. It does not cover turning, back views or occlusion. Code and weights are not stated. — [OIE arXiv](https://arxiv.org/html/2510.07654v1)
- TripVVT (arXiv 2604.27958, Apr 2026, Nanjing Univ./ByteDance et al.) built 10,031 training triplets in this order: Nano Banana dresses the first frame in a new garment, then **Wan-Animate guided inpainting** spreads it through the clip. The inpainting is conditioned on that frame, a ViTPose pose sequence and the source video with the garment regions masked (SegFormer, propagated with SEC). Clips are 121 frames. A two-stage filter (Gemini-2.5-Flash, then manual review) targeted identity shifts, temporal flicker and editing artifacts. **Rejection rates are not reported.** — [TripVVT arXiv](https://arxiv.org/html/2604.27958v1)
- TripVVT categories are upper, lower and full-body garments. **Shoes are not a category.** A limitations example shows boots and a skirt changing when they should not, and a backpack disappearing. — [TripVVT arXiv](https://arxiv.org/html/2604.27958v1)
- The TripVVT model is built on Wan2.1-Fun-14B-control plus the MagicTryOn backbone, with coarse human mask + pose + garment tokens. On TripVVT-Bench its Gemini-judged success rate is 91%, against 78% for Kling, 43% for MagicTryOn, 9% for ViViD and 4% for CatV2TON. Its VFID-I is 20.72 vs 22.42 for Kling, and 67.6% of users ranked it first (2,500 votes). The coarse mask costs some background fidelity: BG-L1 0.085 vs MagicTryOn 0.052. Ablations: removing pose pushes VFID-I to 33.66, removing the human mask to 33.25. The dataset and benchmark are released, but **model weights are not stated**. — [TripVVT arXiv](https://arxiv.org/html/2604.27958v1)
- DreamVVT is a keyframe version of the same idea. It dresses several keyframes and then propagates with a LoRA-adapted video model, so that unseen regions stay consistent over long clips. It claims 360° rotations, but no code or weights are released. — [DreamVVT arXiv](https://arxiv.org/abs/2508.02807); [DreamVVT GitHub](https://github.com/Virtu-Lab/DreamVVT)
- OmniTryOn puts the wearable image's latent in as the **first frame** of the target latent (the "First Frame Wearable Cache") and processes it with full attention, so detail spreads to later frames. On a 96-frame clip with fast body rotation and heavy self-occlusion, the authors say it keeps high-frequency textures and keeps motion and background stable, although it was trained on 49 frames. The stated failure is a mild lighting mismatch outdoors. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)

**Character replacement (pose-driven regeneration of the masked person)**
- Wan-Animate replacement mode (arXiv 2509.14055) works like this. The reference image is VAE-encoded. The person region in the video is zeroed out, and a binary mask (1 = environment, 0 = subject) makes the model regenerate **only the subject**, so the original background is kept. Pose comes from ViTPose and is added to the noise latents. Face crops are injected through "Face Blocks" every 5 layers of the 40-layer 14B model. — [Wan-Animate arXiv](https://arxiv.org/html/2509.14055v1)
- A relighting LoRA (trained on IC-Light relit data) makes the new subject match the scene lighting. Without it, the subject's lighting stays close to the reference image and can look out of place. — [Wan-Animate arXiv](https://arxiv.org/html/2509.14055v1)
- Long videos are made in 78-frame segments (1 reference + 77). Each new segment starts from the last 1 or 5 frames of the previous one. Resolution is chosen to give about the token count of 1280×720. Pose retargeting is not recommended in replacement mode, and very different body shapes can cause deformation. **Clothing handling and back views are not discussed in the paper.** — [Wan-Animate arXiv](https://arxiv.org/html/2509.14055v1)
- A third-party Wan 2.2 Animate guide reports drift when the character turns away, because the reference image carries little information about the back. Its suggested fixes: keep back and profile moments short, describe the back of the garment in the prompt, or use a multi-view character sheet (front, side, 3/4) as the reference. This is one guide's advice, not a benchmark. — [wan-animate.com guide](https://wan-animate.com/posts/wan-2-2-animate-motion-types-style-consistency-guide)
- A RunningHub community workflow (Chinese) changes outfits in two steps: first a dedicated video outfit-change workflow, then a Wan-Animate pass, "to reduce issues caused by clothing differences". — [RunningHub post](https://www.runninghub.ai/post/1977660761738739714/)
- Wan-Animate-2-14B was released on 7 Aug 2026 (Apache-2.0, paper arXiv 2608.06009). It takes driving videos directly with no separate motion extractor, adds text-driven viewpoint control, and ships a 10-step no-CFG distilled model and a "Lite" streaming variant. The model card mentions only character animation and **does not mention a replacement mode**. ComfyUI support is still a to-do. — [Wan-Animate-2 HF card](https://huggingface.co/Wan-AI/Wan-Animate-2-14B)
- Vanast argues that two-stage pipelines (image try-on, then a human-animation model) cause front-back inconsistency, and reports beating such pipelines (e.g. OmniTry + DisPose; MagicTryOn/SwiftTry baselines) on L1, PSNR, LPIPS, FID and VFID. — [Vanast arXiv](https://arxiv.org/html/2604.04934v2); [Vanast CVPR supp](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cha_Vanast_Virtual_Try-On_CVPR_2026_supplemental.pdf)

**General masked or reference video editing**
- VACE (ICCV 2025) combines text, image, video and mask into one condition. "Swap Anything" = reference-to-video + inpainting, with the mask marking the region to replace. Inputs are src_video, src_mask and src_ref_images. — [VACE arXiv](https://arxiv.org/html/2503.07598); [VACE README](https://raw.githubusercontent.com/ali-vilab/VACE/main/README.md)
- On OmniTryOn's TryAny-Bench, VACE scores VFID_I 17.975, VFID_R 1.653, SSIM 0.801 and LPIPS 0.173. OmniTryOn scores 14.704 / 0.235 / 0.821 / 0.144 and MagicTryOn 18.256 / 0.654 / 0.820 / 0.162. VLM average: OmniTryOn 9.23, VACE 8.03, MagicTryOn 7.85. Humans preferred OmniTryOn in 70.5–93.3% of pairwise comparisons, ties excluded. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- EasyV2V (CVPR 2026) reports that simply encoding the mask with the video VAE beats Wan VACE's dedicated mask branch on its benchmark. — [EasyV2V CVPR 2026 supp](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Mai_EasyV2V_A_High-quality_CVPR_2026_supplemental.pdf)
- A community ComfyUI workflow loads face and clothing as separate reference images for Phantom, and uses Wan VACE for the background, to keep the outfit stable. This is one creator's tutorial. — [aistudynow VACE+Phantom](https://aistudynow.com/wan-vace-advanced-workflow-how-to-keep-faces-clothes-backgrounds-consistent/)

**General first-frame propagation models**
- FFP-300K (arXiv 2601.01720) is about 290K pairs of 720p, 81-frame videos built with VACE. Its propagation model is a rank-128 LoRA on Wan2.1 Fun-Control. At inference it uses **only the source video + the edited first frame**: no depth, flow or per-video tuning. — [FFP-300K arXiv](https://arxiv.org/html/2601.01720v2)
- FFP-300K VLM scores on EditVerseBench (Qwen2.5-VL-72B judge): 7.600–7.631 for its model, against 7.341 for Señorita (with Qwen-Edit first frames), 7.154 for Aleph, 7.104 for EditVerse and 6.072 for VACE. Baseline failures it lists: unsuitable edited first frames, lost source content, flicker (EditVerse) and mosaic artifacts (Señorita). It does not discuss content that is invisible in the first frame (turning). Code and weights are not stated (project page ffp-300k.github.io). — [FFP-300K arXiv](https://arxiv.org/html/2601.01720v2)
- LoRA-Edit (arXiv 2506.10082) fine-tunes a mask-aware LoRA per input video so the edited first frame follows the original motion. I2VEdit is an earlier first-frame-guided method using image-to-video diffusion. GenProp (CVPR 2025) is "generative video propagation". — [LoRA-Edit arXiv](https://arxiv.org/html/2506.10082v2); [I2VEdit](https://i2vedit.github.io); [GenProp CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Generative_Video_Propagation_CVPR_2025_paper.pdf)
- Lucy Edit Dev (Decart, open weights 2025-09-18, Wan2.2-5B based) is an instruction-guided video editor that lists "clothing & accessory changes". It is under a **non-commercial licence**, takes about 81 frames per run, and needs about 28 GB according to a third party. Lucy Edit 1.1 Dev adds LoRA and fine-tuning scripts. — [Lucy Edit Dev HF](https://huggingface.co/decart-ai/Lucy-Edit-Dev); [WaveSpeed blog](https://wavespeed.ai/blog/posts/introducing-decart-lucy-edit-dev-on-wavespeedai)

### Inferences
- The user's earlier failure (the right shoe, but the trousers rewritten as shorts, recoloured, with a grey box and a halo) fits an **unmasked, instruction-style** propagator. Nothing limited which pixels the model could change, and the text instruction competed with the first frame. Pipelines that add (a) a garment-region or person mask, (b) a pose sequence and (c) the dressed first frame or reference are the ones whose papers report background and face preservation (Wan-Animate replacement, TripVVT, OIE, MagicTryOn). TripVVT's ablation shows that removing pose or mask roughly doubles the error (VFID-I about 21 → about 33).
- Back view: every first-frame method has to invent the back of the outfit. Ways to reduce this: (1) also make a back-view keyframe with FLUX.2 and use keyframe propagation (the DreamVVT idea), (2) give a multi-view reference sheet, as the Wan-Animate guide suggests, (3) describe the back of the garment in the prompt.
- Feet and shoes: masked replacement regenerates the feet in every frame from pose. Pose skeletons (ViTPose/DWPose) have few foot keypoints, so expect the shoe's design to drift over time. Including the feet in the mask is necessary for a shoe change but makes this drift risk larger. No paper measures shoe consistency in video.
- Flicker: Wan-Animate and VACE generate whole segments jointly with overlapping-frame continuation, so frame-to-frame flicker is usually low inside a segment. The risk is at segment joins: a 10 s clip at 720p needs at least 2 segments in Wan-Animate.

### Gaps
- Not studied in detail: TokenFlow, Rerender-A-Video, StableVideo, AnyV2V, FlowEdit-based propagation, UniAnimate and Animate Anyone. These are older SD-era or zero-shot methods; no 2026 evidence was found that they beat Wan-based propagation for clothing.
- No Reddit r/StableDiffusion threads specifically on "outfit swap VACE / Wan-Animate / shoe swap" surfaced in searches, so there are no community failure-rate numbers.
- No paper reports a metric for front-back consistency or shoe consistency in video.
- Whether Wan-Animate-2 keeps a replacement (masked) mode; the paper (arXiv 2608.06009) was not read.
- Weight availability for OIE, FFP-300K and LoRA-Edit was not confirmed.

## 4. Best trade-off pipeline for top + bottom + shoes in a ≤10 s video with a moving, turning person

### Takeaway
The best-supported open pipeline is a **masked, pose-driven propagation of a FLUX.2-dressed first frame**. Concretely: FLUX.2 [dev] all-in-one keyframe → Wan2.2-Animate in replacement mode (or an equivalent Wan Fun-Control / VACE masked setup), using a SAM2 mask covering clothes, legs and feet, ViTPose pose, and the dressed frame as reference. This is essentially the recipe TripVVT used to make 10K training videos. OmniTryOn is the main dedicated alternative that handles shoes, with weights released, but multi-item behaviour, licence and setup are unclear. No published evidence shows any open pipeline carrying top + bottom + shoes through a person turning around without inventing the back view.

### Cited Findings
- First-frame edit + Wan-Animate guided inpainting with a garment mask + pose was reliable enough to make **10,031 filtered training triplets** (121 frames each). Filtering removed identity shifts, flicker and artifacts; rejection rates unknown. — [TripVVT arXiv](https://arxiv.org/html/2604.27958v1)
- Wan-Animate replacement regenerates only the masked subject, keeps the environment, and has a relighting LoRA. Licence of the Wan2.2-Animate-14B weights is Apache-2.0 per a HF copy of the model card. — [Wan-Animate arXiv](https://arxiv.org/html/2509.14055v1); [HF Wan2.2-Animate-14B README (mirror)](https://huggingface.co/aiplexdeveloper/Wan2.2-Animate-14B/blob/main/README.md)
- ComfyUI has official Wan2.2 Animate templates with a "Mix" (replace the character) mode. — [Comfy docs](https://docs.comfy.org/tutorials/video/wan/wan2-2-animate); [Comfy hub](https://comfy.org/hub/workflows/wan2-2-animate-automatic-character-replacement-f49b24114ea9/)
- OmniTryOn beats VACE and MagicTryOn on TryAny-Bench (VFID_I 14.70 vs 17.98 / 18.26) and lists shoes, with checkpoints released. Its dataset is small (1,460 pairs, built with teacher models and manual filtering), and its VLM metric uses a proprietary judge. — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514); [GitHub](https://github.com/xcltql666/OminTryOn)
- OIE shows that a lightweight LoRA on Wan2.1-I2V-14B plus a dressed first frame and pose beats MagicTryOn on VFID (9.40 vs 12.20). Weights not stated. — [OIE arXiv](https://arxiv.org/html/2510.07654v1)
- Vanast says two-stage (image try-on → animation) pipelines suffer front-back inconsistency, and its single-stage model beats them. However, it does not cover shoes and its release is unconfirmed. — [Vanast arXiv](https://arxiv.org/html/2604.04934v2)

### Inferences
- Recommended order of experiments:
  1. Dress the first frame with FLUX.2 [dev] (top + bottom + shoes, already working).
  2. Optionally make a back-view keyframe with FLUX.2.
  3. Propagate with Wan2.2-Animate replacement, with the mask limited to the clothing, leg and foot region rather than the whole person, so the face and background are not regenerated.
  4. Composite the original pixels back outside the mask to guarantee no change elsewhere. This mirrors the user's "paste-back box" idea for shoes, done per frame with the SAM2 mask.
- As a comparison test, run OmniTryOn item by item (top, then bottom, then shoes) on the same clip. Its released weights and 14B Wan base make it a fair A/B, but chaining three passes will build up artifacts.
- Avoid unmasked instruction editors (Lucy Edit, JoyAI-style) for this task. They have no way to protect the trousers and other regions that should stay the same.
- Expect the shoes to be the weakest part in motion: few foot keypoints, small region, high-frequency logos. A per-frame shoe-region refinement pass (e.g. an image model on crops) would add flicker unless it is temporally consistent. That is untested.

### Gaps
- No head-to-head comparison found between Wan-Animate replacement and VACE masked swap for clothing.
- No public demo of top + bottom + shoes propagated through a 360° turn with any open model.
- OmniTryOn licence unknown. FLUX.2 [dev] licence terms (non-commercial) were not re-verified in this session.

## 5. Runtime / VRAM per 10 s clip on an H100

### Takeaway
No source publishes H100 timings for Wan-Animate, VACE or OmniTryOn on a 10 s clip. The closest official numbers are for the Wan2.2 A14B base. Per default clip: about 5.4 min at 480p and 17.4 min at 720p on one H100, with peak memory 41.3 GB and 59.8 GB. So a 10 s, 14B-class propagation at 720p is roughly 30–40 min on one H100 without speed-ups, or about 10–12 min at 480p. Distilled 10-step or 4-step variants cut this by several times.

### Cited Findings
- Wan2.2 T2V-A14B, single GPU: 480p takes 5.4 min on H100 (13.1 min on A100), 720p takes 17.4 min on H100 (45.6 min on A100). Peak memory is 41.3 GB at 480p and 59.8 GB at 720p. — [Wan2.2 README via PyPI](https://pypi.org/project/wan22/)
- A third-party hosting guide gives about 10–12 min for a 720p 5 s 14B generation on H100 PCIe, and about 65–80 GB at 720p even with FP8. No named source, so treat as rough. — [Spheron guide](https://www.spheron.network/blog/deploy-wan-2-5-gpu-cloud/)
- OmniTryOn's average inference time on TryAny-Bench is 186 s, against 356 s for MagicTryOn, 217 s for VACE, 216 s for ViViD and 220 s for CatV2TON. Training clips are 49 frames; the inference GPU was not stated in the text read (training used 8×H200). — [OmniTryOn arXiv](https://arxiv.org/html/2606.08514)
- OIE: 12.41 s per iteration (Wan2.1 base 12.38 s, MagicTryOn 13.69 s), 25 steps, 81-frame clips; the GPU was not stated in the text read. — [OIE arXiv](https://arxiv.org/html/2510.07654v1)
- Wan-Animate generates in 77-frame segments with 1–5 frames of overlap, at about 1280×720 tokens. — [Wan-Animate arXiv](https://arxiv.org/html/2509.14055v1)
- Wan-Animate-2 has a distilled model at 10 steps with no CFG, against 40 steps for the base. Repo defaults assume 8×A800 at 720p and 2×A800 at 480p. No H100 timings are given. — [Wan-Animate-2 HF card](https://huggingface.co/Wan-AI/Wan-Animate-2-14B)
- OmniTry (image) needs at least 28 GB of VRAM in bf16. Lucy Edit Dev (5B video) needs about 28 GB according to a third party. — [OmniTry GitHub](https://github.com/Kunbyte-AI/OmniTry); [WaveSpeed blog](https://wavespeed.ai/blog/posts/introducing-decart-lucy-edit-dev-on-wavespeedai)

### Inferences
- OIE's 12.41 s/it × 25 steps comes to about 5.2 min of denoising per 81-frame clip on its (unstated) GPU. A 10 s clip at 16 fps (about 161 frames) would need 2 such windows, so about 10–11 min plus VAE and preprocessing.
- For Wan2.2-Animate-14B replacement on a 10 s, 720p clip, scaling from the official A14B figures gives about 2 segments × about 15–18 min, so 30–40 min on one H100 at about 60–80 GB. At 480p it is about 10–12 min at about 40 GB. Step-distilled variants (10 steps, no CFG, as in Wan-Animate-2) should bring 720p to under about 8 min. All of these are estimates and need benchmarking on Modal.
- Preprocessing (SAM2 masks, ViTPose) adds about a minute. The FLUX.2 [dev] first frame adds about 1 min (the user's own number).

### Gaps
- There are no measured H100 numbers for Wan2.2-Animate-14B, Wan-Animate-2, VACE-14B or OmniTryOn on 10 s clips. Even the frame rate and frame count Wan-Animate uses for a 10 s clip were not confirmed.
- Speed-ups (LightX2V/CausVid-style 4-step LoRAs, FP8, sequence parallelism) were not researched for Animate specifically.
