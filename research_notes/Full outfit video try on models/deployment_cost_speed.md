# Deployment cost, speed and VRAM of open video generation/editing models for video try-on on Modal (as of Dec 2026)

Research date: 2026-12-05. Prices were read from modal.com/pricing on that date. Benchmark dates are given where the source states them. "Search-result snippet" means the page itself was not opened and the figure comes from a search summary; treat those figures as lower confidence.

Shared assumptions used in the Inferences sections:
- A "10 s phone clip" = 161 frames at Wan's native 16 fps. Wan models are trained on 81 frames, so the clip is run as 2 windows of 81 frames (overlap included, cost about 2.1x one window). One 161-frame pass would have about 2x the tokens and about 2.3-2.6x the compute, and it goes past the training length.
- Wan latent tokens per 81 frames (VAE 4x8x8, patch 1x2x2): 480x832 = 21x30x52 = 32,760 tokens; 624x832 = 42,588 (1.30x); 720x1280 = 75,600 (2.31x). Measured 720p/480p time ratio for Wan 14B is 974/366 = 2.66x (LightX2V table below). So time scales about as tokens^1.17, which makes 624x832 about 1.36x the cost of 480x832.
- H100 GPU-only cost = $0.001192/s = $0.0715/min = $4.29/h.

## 1. Modal GPU prices and cold-start / weight-loading behaviour

### Takeaway
On Modal (Dec 2026), an H100 costs $4.29/h ($0.001192/s). The H200 is 1.16x that price and the B200 1.75x. The A100-80GB is 0.63x and the L40S 0.46x. Modal no longer lists an A10G, only an A10 at $0.99/h. Cold starts for 30-80 GB of weights are dominated by weight reads (about 1-3 GB/s from a Volume) and by torch.compile warm-up. Expect roughly 1-4 minutes of billed GPU time per cold start unless you use snapshots, compile caches or a warm container.

### Cited Findings
- Modal on-demand per-second GPU prices (Dec 2026): B300 $0.002497/s ($8.99/h); B200 $0.002081/s ($7.49/h); H200 SXM $0.001386/s ($4.99/h); H100 SXM5 $0.001192/s ($4.29/h); RTX PRO 6000 $0.000942/s ($3.39/h); A100-80GB $0.000747/s ($2.69/h); A100-40GB $0.000608/s ($2.19/h); L40S $0.000553/s ($1.99/h); A10 $0.000275/s ($0.99/h); L4 $0.000206/s ($0.74/h); T4 $0.000150/s ($0.54/h). No A10G is listed. — [Modal pricing](https://modal.com/pricing)
- CPU is billed at $0.0000131 per core per second (1 physical core = 2 vCPU) and memory at $0.00000222 per GiB per second. Volumes cost $0.09/GiB/month with 1 TiB/month free. Egress is $0.04/GiB. — [Modal pricing](https://modal.com/pricing)
- The Starter plan has $30/month of free credits and a limit of 10 concurrent GPUs. Choosing a region costs 1.15x-1.75x. Non-preemptible execution costs 3x base prices. — [Modal pricing](https://modal.com/pricing)
- Caching weights in a Modal Volume makes them load about 10x faster, at about 1-3 GB/s. Modal recommends loading weights into the Volume before launching the server. — [Modal "very large models" example](https://modal.com/docs/examples/very_large_models) (search-result snippet)
- Containers boot in about 1 s, but global-scope code and `@modal.enter` must finish first. For models in the tens of GB, pre-downloading weights "can reduce boot times from minutes to seconds". `scaledown_window` defaults to 60 s (range 2 s to 60 min). Idle warm containers (`min_containers`, `buffer_containers`, longer scaledown) are billed. — [Modal cold-start guide](https://modal.com/docs/guide/cold-start)
- GPU memory snapshots (alpha, July 30, 2025) capture GPU memory and CUDA state. Reported cold starts: Parakeet about 20 s down to as low as 2 s; ViT with torch.compile 8.5 s down to 2.25 s; vLLM Qwen2.5-0.5B 45 s down to 5 s ("up to 10x"). They need drivers in the 570/575 branch and compatible GPU hardware on restore. Enable with `enable_memory_snapshot=True` and `experimental_options={"enable_gpu_snapshot": True}`. — [Modal blog: GPU memory snapshots](https://modal.com/blog/gpu-mem-snapshots)
- Modal docs say GPU memory snapshots "do not speed up model loading from storage". If weight loading dominates startup, they may not help and can add overhead. — [Modal GPU snapshot example](https://modal.com/docs/examples/gpu_snapshot) (search-result snippet)
- Measured cold start of Wan2.1-T2V-1.3B on an H100 (fal.ai, not Modal). Baseline `setup()` took 275 s: imports 26 s, weights 46 s, compile+warm-up 203 s. Optimized steady state took 96 s: weights 7.7 s with a packed loader, compile cached at 78 s. The first boot with packing took about 468 s. Compile+warm-up was about 74% of the baseline boot. A tiny 17-frame, 8-step generation took 6.41 s. — [fal.ai cold-start example](https://fal.ai/docs/examples/serverless/cut-cold-starts)

### Inferences
- Reading 30 GB of weights (a Wan 14B DiT in BF16 plus the T5 text encoder) at 1-3 GB/s takes about 10-30 s. Reading 80 GB (Wan2.2 A14B with both experts plus T5) takes about 27-80 s. Python imports, moving weights to the GPU and (optionally) compile come on top. A realistic cold start is about 1-4 min of H100 time, roughly $0.07-0.29 per cold start, on top of the per-clip costs below.
- With limited credits, cold-start cost matters about as much as acceleration for occasional demo use. A 60 s scaledown wastes up to about $0.07 per request on an H100 after each job. Keeping a container warm for one hour costs $4.29, the same as about 4 un-accelerated 14B clips at 480p.
- Price/performance between GPUs (inference, not measured here): an A100-80GB needs to be within 1.6x of H100 speed to be cheaper per clip. Hopper-only FA3 and FP8 tensor cores usually make the H100 faster than that for DiT video, so the H100 is likely cheaper per clip. A B200 needs more than 1.75x H100 speed to be cheaper per clip. The H200 (141 GB) is mainly worth its 16% premium when a model does not fit in 80 GB, for example Wan2.1-14B at 720p in BF16 (81 GB peak, see section 2) or Wan2.2 A14B with both experts resident.
- CPU and RAM are billed on top of the GPU. For example, 4 physical cores plus 64 GiB RAM ≈ $0.19/h + $0.51/h ≈ $0.70/h, which adds about 16% to an H100. This is a calculation from published rates; whether billing uses requested or used memory was not checked.

### Gaps
- Official Modal figures for Volume read throughput (only the "1-3 GB/s" example statement was found), and whether GPU memory snapshots work for 30-80 GB models or multi-GPU containers.
- No Modal-published Wan, VACE or Hunyuan video example with timings was found.

## 2. Measured inference times and peak VRAM per candidate model

### Takeaway
The best-documented numbers are for Wan2.1-I2V-14B, which is the backbone of MagicTryOn-14B and the base family of VACE-14B, Phantom-14B and Wan-Animate. On one H200 (comparable compute to an H100), one 81-frame clip with 40 steps and CFG takes about 366 s at 480x832 (71 GB peak) and 974 s at 720p (81 GB peak, which does not fit an 80 GB H100 in BF16 without offload or FP8). The 1.3B models need about 8-12 GB and run roughly 4-8x faster. Exact official per-GPU tables for Wan2.1/2.2 are published only as images, and no VACE-, Phantom- or Animate-specific timings were found.

### Cited Findings
**Wan2.1 (T2V/I2V 1.3B and 14B; VACE)**
- Wan2.1-T2V-1.3B "requires only 8.19 GB VRAM" and makes a 5 s 480p video on an RTX 4090 in "about 4 minutes" (with `--offload_model True --t5_cpu`). T2V-14B defaults to 50 steps and I2V-14B to 40. VACE: 480p (about 81x480x832) runs on both 1.3B and 14B; 720p (81x720x1280) runs on 14B only. The official per-GPU efficiency table exists only as an image (`assets/comp_effic.png`). — [Wan2.1 README](https://github.com/Wan-Video/Wan2.1)
- Wan2.1-I2V-14B, 81 frames, 40 steps, CFG on, on one H200 (LightX2V benchmark; historical runs without exact dates). Official code: 480p **366 s / 71 GB peak**, 720p **974 s / 81 GB peak**. FastVideo: 292 s / 26 GB (480p), 914 s / 40 GB (720p). LightX2V BF16: 216 s / 50 GB (480p), 751 s / 57 GB (720p). LightX2V FP8: 191 s / 35 GB (480p), 671 s / 43 GB (720p). LightX2V FP8 + 4-step distill: **14 s** (480p), **44 s** (720p). LightX2V FP8 + TeaCache 0.2: 107 s (480p), 344 s (720p). — [LightX2V benchmark_source.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/getting_started/benchmark_source.md)
- The same benchmark on an RTX 4090 (24 GB) with FP8 and block offload: 480p 630-738 s at 12-16 GB, and 63-68 s with 4-step distill. 720p 2169-2473 s at 18-23 GB, and 171-183 s distilled. The Wan2GP baseline ran out of memory at 720p. — [LightX2V benchmark_source.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/getting_started/benchmark_source.md)
- SGLang, measured 2026-09-29, Wan2.1-I2V-14B-480P, 480x832, 81 frames, 40 steps, BF16, RTX 4090: 1 GPU took 840 s (20.7 s/step) with 12.5 GiB GPU peak and 59 GiB host RAM (offloaded). — [SGLang Wan2.1 cookbook](https://docs.sglang.io/cookbook/diffusion/Wan/Wan2.1.md)
- SGLang reference: Wan2.1-T2V-14B on an NVIDIA B200 took 1958 s at 59.7 GB baseline, and 557 s at 69.3 GB with Cache-DiT. Resolution and steps were not stated. — [SGLang Wan2.1 cookbook](https://docs.sglang.io/cookbook/diffusion/Wan/Wan2.1.md)
- TeaCache's table on one A800, no cache: Wan2.1 T2V-1.3B about 175 s; T2V-14B about 55 min; I2V-480p about 735 s; I2V-720p about 29 min. A second table (GPU not stated) gives 1.3B about 97 s, 14B about 1829 s, I2V-480p about 385 s and I2V-720p about 903 s. — [TeaCache4Wan2.1](https://github.com/ali-vilab/TeaCache/tree/main/TeaCache4Wan2.1)
- Wan 2.1 1.3B at 480p: about 1040 ms per diffusion step on an H100 (single GPU, with CFG, 81 frames per the FlashDreams chart description). — [NVIDIA FlashDreams benchmarks](https://nvidia.github.io/flashdreams/pr-preview/pr-267/benchmarks.html) (search-result snippet)
- VACE-14B in ComfyUI on an RTX 4090: 640x640x49 frames took about 7 min; 720x1280x81 frames took about 40 min. — [ComfyUI VACE tutorial](https://docs.comfy.org/tutorials/video/wan/vace) (search-result snippet)

**MagicTryOn**
- The README says the backbone is the Wan2.1 DiT and "We adopt Wan2.1-I2V-14B as the base model". Releases: weights 2025-06-09; **MagicTryOn-1.3B 2025-12-26**; **MagicTryOn-Turbo 2026-04-19**. No VRAM, timing or acceleration figures are given. — [Magic-TryOn README](https://github.com/vivoCameraResearch/Magic-TryOn)
- Paper v3 says it fine-tunes Wan2.1-Fun-Control weights (derived from Wan2.1-I2V). This is slightly different from the README's wording. Timing on ViViD, 624x832, 64 frames, one **NVIDIA H20 (96 GB)**: MagicTryOn (20 steps) **345.3 s, 51.51 GB**. MagicTryOn-Turbo (4-step causal DMD) **6.69 s, 21.32 GB**. Fine-tuned Wan2.1-I2V 359.6 s, 56.55 GB. MagicTryOn-Hunyuan 205.1 s, 20.02 GB. CatV2TON 209.1 s, 27.66 GB. ViViD 204.2 s, 62.59 GB. — [MagicTryOn paper v3](https://arxiv.org/html/2505.21325v3)
- Turbo against full MagicTryOn on ViViD: paired SSIM 0.8745 vs 0.9011; VFID-I 9.41 vs 8.40; LPIPS 0.0624 vs 0.0602; unpaired VFID-R 0.496 vs 0.320. Turbo is worse on every metric. — [MagicTryOn paper v3](https://arxiv.org/html/2505.21325v3)

**Wan2.2 (A14B MoE, TI2V-5B, Animate, VACE-Fun)**
- The T2V-A14B, I2V-A14B and S2V-14B single-GPU commands need "at least 80GB VRAM" (with `--offload_model True --convert_model_dtype`). TI2V-5B needs at least 24 GB and makes "a 5-second 720P video in under 9 minutes on a single consumer-grade GPU". The official timing table is an image (FA3 on Hopper, averages after warm-up). Wan-Animate replacement mode preprocesses at `--resolution_area 1280 720` and runs with `--replace_flag --use_relighting_lora`. No Animate memory figure is given. — [Wan2.2 README](https://github.com/Wan-Video/Wan2.2)
- Wan2.2 I2V-A14B, 1280x720, 81 frames, 40 steps on **8xH100** (Ulysses 8, FSDP): baseline with FA2 took **250.7 s**. — [Morphic via DEV, Nov 2025](https://dev.to/muhammad_aliafridi_35ece/boosting-wan22-i2v-inference-on-8-h100s-25-faster-with-sequence-parallelism-magcache-4pfn)
- Vendor estimate for Wan 2.2 14B on an H100 PCIe: about 10-12 min for a 720p 5 s clip and about 4 min at 480p. 720p with FP8 "still needs about 65-80GB". — [Spheron blog](https://www.spheron.network/blog/deploy-wan-2-5-gpu-cloud/) (search-result snippet; vendor, unverified)
- Wan2.2 TI2V-5B on one A100, 81 frames at 832x480: 37.3 s, described as 11.5x faster than Wan2.1-14B. The tests skipped CFG. — [Loomis Painter paper](https://arxiv.org/pdf/2511.17344) (search-result snippet; PDF too large to verify)
- LightX2V supports Wan2.1-VACE-14B, **Wan2.2-VACE-Fun-A14B**, Wan2.2-Animate-14B and **Wan2.2-Animate-2-14B (distilled)**, plus Wan2.2 4-step I2V 720p models (Apr 20, 2026). It claims "over 50x" end-to-end speed-up for Wan2.2 NVFP4-Sparse at 4 NFE versus 40 NFE on an RTX 5090 (May 29, 2026). — [LightX2V README](https://github.com/ModelTC/LightX2V)

**Phantom**
- About 70 GB of VRAM is recommended for Phantom-14B, and an FP8 variant exists. — [Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html) (search-result snippet; community, unofficial)
- fal's hosted Phantom-14B accepts 81-100 frames (default 81). — [fal Phantom 14B API](https://fal.ai/models/fal-ai/phantom/14b/api) (search-result snippet)

**HunyuanVideo / HunyuanVideo-1.5 / HunyuanCustom**
- HunyuanVideo (13B), batch 1: 720x1280x129 frames needs **60 GB** peak; 544x960x129 frames needs **45 GB**. An 80 GB GPU is recommended. FP8 weights save about 10 GB. xDiT latency for 1280x720, 129 frames, 50 steps: 1 GPU 1904 s; 2 GPUs 934 s; 4 GPUs 514 s; 8 GPUs 338 s (GPU model not stated). HunyuanCustom (multimodal customized generation) was released 2025-05-09. — [HunyuanVideo README](https://github.com/Tencent-Hunyuan/HunyuanVideo)
- HunyuanVideo-1.5 (released 2025-11-21) needs a minimum of 14 GB with offloading. The step-distilled 480p I2V model (2025-12-05) runs on one RTX 4090 "within 75 seconds" (8 or 12 steps recommended). CFG-distilled models give about 2x. Sparse attention gives 1.87x for 10 s 720p versus FA3 (H-series GPUs only). There is no official video-to-video or editing mode; the community OmniWeaving project adds V2V editing and reference-to-video. — [HunyuanVideo-1.5 README](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)

**LTX-Video**
- LTXV-13B distilled v0.9.7 "generates HD videos in 10 seconds, with low-res preview after just 3 seconds (on H100)". The default 1216x704 at 30 fps is "still real time on H100 with the distilled model". The FP8 distilled 13B is described as real time on an H100. It supports video-to-video, multiple conditions, pose/depth/canny IC-LoRAs (Jul 2025), and works best under 720x1280 and fewer than 257 frames. LTX-2.5 (Aug 11, 2026) supersedes LTX-Video, and this repo is no longer actively developed. — [LTX-Video README](https://github.com/Lightricks/LTX-Video)

### Inferences
- **H100 baseline for 14B Wan-family models** (MagicTryOn-14B, VACE-14B, Phantom-14B, Wan-Animate-14B, Wan2.2 A14B per active expert). One 81-frame window at 480x832 with 40 steps and CFG should take about 370-420 s on one H100. The H200 measured 366 s, and the two have the same dense BF16 compute; H200 bandwidth gives a small edge. At 624x832 the estimate is about 500-570 s; at 720x1280 about 975-1100 s. VACE adds context blocks to the backbone, so expect roughly +10-25% on top; the exact overhead was not measured.
- **720p with 14B in BF16 on one 80 GB H100 is at the limit** (81 GB official peak on an H200). Plan on FP8, a lighter framework (LightX2V BF16 at 57 GB) or an H200.
- **MagicTryOn-14B on an H100.** The paper's 345 s on an H20 (624x832, 64 frames, 20 steps) and the Wan-based scaling give different answers. Scaling the H20 time by the H20/H100 compute gap (roughly 4-6x on paper) gives about 60-90 s. Scaling from the Wan I2V-14B baseline (20 steps × about 13-14 s per CFG step at about 34k tokens) gives about 250-280 s if MagicTryOn runs two forward passes per step. The true number probably lies between these, because MagicTryOn's CFG and conditioning setup is not documented. Measure it before committing.
- **MagicTryOn-Turbo** (6.69 s on an H20 for 64 frames) would cost well under $0.02 per 10 s clip on an H100 if the speed holds. It is causal (chunked with a KV cache) and 4-step. The paper shows a measurable fidelity drop: SSIM −0.027 and unpaired VFID-R about +55%.
- **1.3B models** (MagicTryOn-1.3B, VACE-1.3B): about 1.0 s per CFG step at 480x832 on an H100 (FlashDreams snippet), so about 1.4 s per step at 624x832. That gives about 28 s of denoising for 20 steps per 81-frame window, plus VAE and encoders (estimated 5-15 s). This is roughly 8-12x cheaper per step than 14B at the same resolution. The user's own engine logs should override this estimate.

### Gaps
- The official Wan2.1 and Wan2.2 per-GPU efficiency tables (H100/H800/H20) are images; their values could not be extracted.
- No measured H100 time or VRAM was found for: Wan2.1 VACE-1.3B/14B at 81 frames, Wan2.2-VACE-Fun-A14B, Wan2.2-Animate-14B (replacement mode), Phantom-14B, HunyuanCustom, or MagicTryOn-1.3B.
- No data was gathered for CogVideoX-based editors (time, VRAM or quality). This needs a separate search.
- The MagicTryOn base model is described inconsistently: the README says "Wan2.1-I2V-14B", paper v3 says "Wan2.1-Fun-Control". Whether MagicTryOn uses CFG with two forward passes is unknown.

## 3. Acceleration tricks: speed-ups and quality costs

### Takeaway
"Free" speed (no visible quality change) comes from better kernels and frameworks: FA3 (about 1.28x), SageAttention2, TF32, torch.compile (about 1.1-1.2x) and an optimized framework such as LightX2V BF16 (1.3-1.7x). Together these give about 1.5-2.6x. Caching (TeaCache, MagCache, Cache-DiT) adds about 1.5-3.5x with small, threshold-dependent artifacts. FP8 adds about 1.1-1.3x more and halves VRAM, with small pixel-level changes. Step distillation (4-8 steps, no CFG) gives 20-50x, but it has the clearest measurable fidelity and motion cost. That makes it the riskiest choice for garment detail.

### Cited Findings
- **TeaCache on Wan2.1** (A800): 1.3B 175 s → 88 s (thresh 0.08); 14B 55 min → 27 min (0.2); I2V-480p 735 s → 300 s (0.26); I2V-720p 29 min → 12 min (0.3). That is about 2.0-2.4x. The authors claim "2x without much visual quality degradation"; `use_ret_steps` gives "faster generation speed and better generation quality (except for t2v-1.3B)". No numeric quality scores are published. — [TeaCache4Wan2.1](https://github.com/ali-vilab/TeaCache/tree/main/TeaCache4Wan2.1)
- **MagCache**: about 1.5-2x on Wan2.2 (2025-08-07), with support for VACE 1.3B/14B (2025-06-17). It claims "better visual quality with a comparable or less latency" than TeaCache on Wan2.1. NeurIPS 2025. — [MagCache](https://github.com/Zehong-Ma/MagCache)
- **Measured stack on Wan2.2 I2V-A14B, 720p, 81 frames, 40 steps, 8xH100** (baseline FA2 250.7 s): FA3 195.1 s (1.28x, "no quality loss"); FA3 + TF32 159.6 s (1.57x); int8 weight-only 170.2 s (1.47x); MagCache E012K2R20 157.1 s (1.6x); MagCache + TF32 121.6 s; FA3 + compile (max-autotune-no-cudagraphs) 172.9 s (1.45x); FA3 + TF32 + MagCache + compile 109.8 s (2.28x, "without any quality degradation"); aggressive MagCache E024K2R10 stack 98.9 s (2.53x, "introduces slight artifacts"). — [Morphic via DEV, Nov 2025](https://dev.to/muhammad_aliafridi_35ece/boosting-wan22-i2v-inference-on-8-h100s-25-faster-with-sequence-parallelism-magcache-4pfn)
- **LightX2V on an H200**, Wan2.1-I2V-14B, against the official code (366 s at 480p / 974 s at 720p): BF16 framework 1.69x / 1.30x; + FP8 (with SageAttention2) **1.92x / 1.45x** with peak VRAM 71 → 35 GB / 81 → 43 GB; + TeaCache 0.2 **3.42x / 2.83x**; + 4-step DMD distill (CFG off) **26.1x / 22.1x**. — [LightX2V benchmark_source.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/getting_started/benchmark_source.md)
- **Cache-DiT** on a B200, Wan2.1-T2V-14B: 1958 s → 557 s (3.5x), with peak memory +16% (59.7 → 69.3 GB). Settings: FN=2, BN=1, warm-up 4, RDT 0.4, TaylorSeer order 2. — [SGLang Wan2.1 cookbook](https://docs.sglang.io/cookbook/diffusion/Wan/Wan2.1.md)
- **Heavy quantization quality**: a GGUF Q4_K_M Wan2.1 (9.4 GiB) gives 19.7 dB PSNR against BF16 with the same seed (480x832, 33 frames). — [SGLang Wan2.1 cookbook](https://docs.sglang.io/cookbook/diffusion/Wan/Wan2.1.md)
- **Attention kernels on H100** (kernel level, not end-to-end): FA3 1.37x over FA2; FP8 FA3 2.63x; SageAttention2 2.61x. — [SageAttention2 paper](https://arxiv.org/pdf/2411.10958) (search-result snippet)
- **Lossless kernel work** (Baseten, updated Nov 1, 2026) on Wan 2.2 at 1280x720, 81 frames: H100 2.6x and B200 3.2x faster than the default runtime, using custom GEMM/RoPE/norm kernels plus Ulysses SP. Described as "fully lossless". An experimental attention cache gives "slight quality drop" for up to about 50% more latency improvement. — [Baseten blog](https://www.baseten.co/blog/wan-2-2-video-generation-in-less-than-60-seconds/)
- **torch.compile cold-start cost**: compile+warm-up of Wan2.1-1.3B on an H100 took about 203 s from scratch and about 78 s with a cache. — [fal.ai cold-start example](https://fal.ai/docs/examples/serverless/cut-cold-starts)
- **Step-distillation LoRAs (lightx2v, CausVid) quality reports**: LightX2V LoRAs on Wan2.2 I2V "tend to produce slow-motion output", and community "motion fix" LoRAs exist. — [HF: Wan2.2 I2V LightX2V Slow-Mo Fix](https://huggingface.co/rzgar/Wan2.2_I2V_LightX2V_Slow-Mo_Fix); the same complaint persists after CFG and strength tweaks — [HF lightx2v/Wan2.2-Lightning discussion #26](https://huggingface.co/lightx2v/Wan2.2-Lightning/discussions/26) (search-result snippets)
- CausVid LoRA strength should rise as steps fall (0.3 at 12 steps, 0.8-1.0 at 4 steps). Fewer steps lower quality "especially motion". Use guidance 1 and shift about 5-7. This applies to Wan 2.1 T2V and VACE. — [Wan2GP LoRA docs](https://huggingface.co/spaces/bilalRHCH/Wan2GP_generate_video/blob/main/docs/LORAS.md) (search-result snippet)
- In Phantom tests, the LightX2V 4-step setup was noisier than expected, and CausVid at 8-12 steps scored higher on quality. — [Phantom distillation and LoRA tests](https://drozbay.github.io/WanTests/PhantomTests/results2_distill_loras.html) (search-result snippet)
- **Try-on-specific distillation cost**: MagicTryOn-Turbo (4-step DMD) against the 20-step model gives SSIM 0.9011 → 0.8745 and unpaired VFID-R 0.320 → 0.496. — [MagicTryOn paper v3](https://arxiv.org/html/2505.21325v3)
- HunyuanVideo-1.5: step-distilled 480p "up to 75%" end-to-end time reduction (4 steps "slightly lower quality"); CFG-distilled about 2x; sparse attention 1.87x; ComfyUI-MagCache 1.7x at 20 steps. — [HunyuanVideo-1.5 README](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- LTX-Video: TeaCache "up to 2x"; distilled 2B is "15x faster"; distilled 13B has a "slight quality reduction". — [LTX-Video README](https://github.com/Lightricks/LTX-Video)

### Inferences
- **Safe for garment fidelity (recommend first):** FA3 (or SageAttention2 on non-Hopper GPUs), TF32 / BF16 kernels and torch.compile with a cache stored on a Modal Volume. Together these give about 1.5-1.8x with no reported quality change. Compile adds about 1-3 min to cold starts unless the cache is persisted.
- **Probably safe at conservative settings:** TeaCache or MagCache at low thresholds (TeaCache ≈ 0.05-0.1 for 1.3B, ≈ 0.1-0.2 for 14B; MagCache E012K2R20-style), about 1.5-2x. Artifacts in published examples appear at aggressive settings. Fine texture such as prints, logos and knit patterns is the most likely casualty, because cache skipping reuses residuals across steps. No garment-specific evaluation exists, so A/B test on your own clips with SSIM or LPIPS against the uncached output.
- **FP8 (weights + activations) on H100:** an extra about 1.1-1.3x on top of the kernel gains, and it halves VRAM. This is what makes 14B at 720p fit on one 80 GB GPU. Small pixel changes are expected. The heavy 4-bit GGUF example (PSNR 19.7 dB vs BF16) shows that aggressive quantization changes outputs noticeably. FP8 is milder, but no FP8 colour or texture metric was found. INT8 weight-only gave 1.47x on 8xH100 with no stated quality issue.
- **Riskiest:** 4-8-step distillation (lightx2v/CausVid LoRAs or DMD students) gives 20-50x but has documented costs: slow motion, noise, and a measurable SSIM/VFID drop in MagicTryOn-Turbo. Distillation LoRAs trained on base Wan may not transfer cleanly to a try-on fine-tune such as MagicTryOn. A model-specific distilled checkpoint (MagicTryOn-Turbo, Wan2.2-Animate-2-14B distilled) is the safer route if you use distillation.
- No source tied any of these tricks to **colour shift** specifically. Colour accuracy should be checked empirically, for example the mean ΔE of the garment region between the reference image and the output.

### Gaps
- No published garment-region fidelity or colour-accuracy evaluation for TeaCache, MagCache, FP8 or step distillation on any try-on model.
- No measured standalone speed-up was found for FirstBlockCache on Wan, or for SageAttention2 end-to-end on an H100 for Wan.
- The FP8 speed-up in isolation from SageAttention on an H100 (LightX2V combines them) was not found.

## 4. Multi-GPU: splitting one clip across 2-4 (or 8) H100s

### Takeaway
Sequence parallelism (xDiT USP: Ulysses and/or Ring, plus optional CFG parallel) works for Wan 14B, HunyuanVideo and Wan2.2. It gives about 2.0x on 2 GPUs, about 3.7x on 4 GPUs and about 3.5-5.6x on 8 GPUs. On 2-4 GPUs it cuts wall-clock time almost in proportion, at roughly the same total GPU-seconds (about +0-10% cost). At 8 GPUs, efficiency drops and the cost per clip rises about 40-130%.

### Cited Findings
- HunyuanVideo with xDiT at 1280x720, 129 frames, 50 steps: 1 GPU 1904 s; 2 GPUs 934 s (**2.04x**); 4 GPUs 514 s (**3.70x**); 8 GPUs 338 s (**5.64x**). — [HunyuanVideo README](https://github.com/Tencent-Hunyuan/HunyuanVideo)
- Wan2.1 multi-GPU uses FSDP + xDiT USP (`xfuser>=0.4.1`, `torchrun --nproc_per_node=N --dit_fsdp --t5_fsdp --ulysses_size N` or `--ring_size N`). `num_heads` must be divisible by `ulysses_size`. The 1.3B model has 12 heads, so the README uses Ring for 8 GPUs. VACE-14B uses the same flags; VACE-1.3B examples are single-GPU only. — [Wan2.1 README](https://github.com/Wan-Video/Wan2.1)
- Wan2.1-I2V-14B at 720p on 8xH100 (ring_size 8): about **3.5x** speed-up over 1 H100, with about 1.1x the per-GPU memory (issue opened 2025-04-09; no maintainer response). — [Wan2.1 issue #314](https://github.com/Wan-Video/Wan2.1/issues/314)
- SGLang, 2026-09-29, Wan2.1-I2V-14B, 480x832, 81 frames, 40 steps on RTX 4090s without P2P: 1 GPU 840 s; 8 GPUs (CFG parallel × Ulysses 4) 198 s, about **4.2x**. — [SGLang Wan2.1 cookbook](https://docs.sglang.io/cookbook/diffusion/Wan/Wan2.1.md)
- Wan2.2 I2V-A14B at 720p, 81 frames, 40 steps on 8xH100 (Ulysses 8): 250.7 s baseline, 98.9-109.8 s with FA3 + TF32 + MagCache + compile. Modal is credited for the multi-GPU infrastructure. — [Morphic via DEV, Nov 2025](https://dev.to/muhammad_aliafridi_35ece/boosting-wan22-i2v-inference-on-8-h100s-25-faster-with-sequence-parallelism-magcache-4pfn)
- Ulysses-8 with Ring-1 is recommended for Wan 2.1 on AMD MI300X. FastUSP reports attention communication at only 5-10% of per-step latency (FLUX and Qwen-Image). — [AMD ROCm USP guide](https://rocm.blogs.amd.com/artificial-intelligence/video-generation-models/README.html), [FastUSP paper](https://arxiv.org/html/2602.10940) (search-result snippets)
- Modal's Starter plan allows up to 10 concurrent GPUs. — [Modal pricing](https://modal.com/pricing)

### Inferences
- Cost against wall-clock for one 14B clip on H100s: 2 GPUs ≈ same cost, half the time. 4 GPUs ≈ +8% cost, about 3.7x faster. 8 GPUs ≈ +40-130% cost, about 3.5-5.6x faster. For a demo where waiting matters, **4xH100 is the sweet spot**. For example, a 14B 480p 10 s clip at about 13-16 min on 1 GPU becomes about 3.5-4.5 min on 4 GPUs for about $1.0-1.25.
- CFG parallel (cond and uncond on separate GPUs) gives an almost perfect 2x on 2 GPUs and is simple to implement. It does nothing for CFG-free distilled models.
- For **1.3B models** (12 heads, about 43k tokens at 624x832), splitting is less attractive. Ulysses can use only 2, 3, 4 or 6 GPUs (8 is not a divisor of 12), communication is a larger share of the much shorter step, and the Wan README gives no 1.3B multi-GPU example besides Ring-8. It is simpler and as cheap to run the 2 windows of a 10 s clip on 2 GPUs in parallel. Window-level parallelism is an obvious option, though no source benchmarks it.
- Multi-GPU cold starts load or shard weights on every GPU, so per-request cold-start cost grows with GPU count unless the container stays warm.

### Gaps
- No measured 2- or 4-GPU scaling numbers were found specifically for Wan 14B on H100s (only 8-GPU data points plus HunyuanVideo's 2/4/8 curve).
- No multi-GPU benchmarks were found for VACE, MagicTryOn or Wan-Animate, and none for multi-GPU cold-start behaviour on Modal.

## 5. Estimate: GPU cost and wall-clock per 10 s clip on 1x H100 (with and without acceleration)

### Takeaway
At Dec 2026 Modal prices, the current kind of engine (1.3B, 624x832, 20 steps, TeaCache) should cost about **$0.05-0.10 GPU-only per 10 s clip** (about 1 min). A 14B Wan-family model (VACE-14B, MagicTryOn-14B, Phantom, Wan-Animate) costs about **$1.0-1.6 per clip (14-23 min)** at 480-624p without acceleration. Quality-safe kernel tricks and conservative caching bring that to **about $0.40-0.80 (6-11 min)**. 720p with 14B costs about **$2.5-3** un-accelerated, or **about $0.9-1.0** with FP8 and caching. Only step-distilled models get 14B below about $0.15 per clip. Add about $0.07-0.30 per cold start and about 16% for CPU/RAM.

### Cited Findings
- H100 = $0.001192/s on Modal (Dec 2026). — [Modal pricing](https://modal.com/pricing)
- Anchors used: Wan2.1-I2V-14B, 81 frames, 40 steps + CFG on an H200: 366 s (480p) / 974 s (720p). LightX2V FP8 1.92x / 1.45x; + TeaCache 3.42x / 2.83x; 4-step distill 14 s / 44 s. — [LightX2V benchmark_source.md](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/getting_started/benchmark_source.md)
- Wan 2.1 1.3B at 480p: about 1.04 s per CFG step on an H100. — [NVIDIA FlashDreams benchmarks](https://nvidia.github.io/flashdreams/pr-preview/pr-267/benchmarks.html) (search-result snippet)
- TeaCache about 2x on Wan2.1. — [TeaCache4Wan2.1](https://github.com/ali-vilab/TeaCache/tree/main/TeaCache4Wan2.1)
- Kernel stack (FA3 + TF32 + compile) 1.76x; + MagCache 2.28x, no reported degradation. — [Morphic via DEV](https://dev.to/muhammad_aliafridi_35ece/boosting-wan22-i2v-inference-on-8-h100s-25-faster-with-sequence-parallelism-magcache-4pfn)
- MagicTryOn-Turbo 6.69 s per 64 frames at 624x832 on an H20. — [MagicTryOn paper v3](https://arxiv.org/html/2505.21325v3)
- HunyuanVideo 1 GPU, 720p, 129 frames, 50 steps: 1904 s (GPU unspecified). — [HunyuanVideo README](https://github.com/Tencent-Hunyuan/HunyuanVideo)
- LTXV-13B distilled: "HD videos in 10 seconds" on an H100. — [LTX-Video README](https://github.com/Lightricks/LTX-Video)

### Inferences
Estimate table. All rows are derived estimates, not measurements. They assume a 10 s clip = 161 frames as 2 × 81-frame windows (2.1x one window) on 1x H100 at $0.0715/min GPU-only, and they exclude cold start and CPU/RAM. "Safe accel" = FA3/Sage + compile + conservative TeaCache/MagCache, about 2.0-2.3x. "FP8 + cache" = LightX2V-style FP8 + Sage + TeaCache 0.2: 3.4x at 480p, 2.8x at 720p. "Distilled" = 4-step DMD/lightx2v with no CFG (quality cost, see section 3).

| Candidate (resolution, steps) | Per 81-frame window, baseline | 10 s clip, baseline (time / $) | 10 s clip, safe accel | 10 s clip, FP8 + cache | 10 s clip, distilled 4-step | Peak VRAM (source) |
|---|---|---|---|---|---|---|
| MagicTryOn-1.3B / VACE-1.3B, 624x832, 20 steps + CFG | ≈ 35-45 s | ≈ 75-95 s / $0.09-0.11 | ≈ 45-65 s / **$0.05-0.08** (≈ current engine) | not needed (VRAM ≈ 10-20 GB, estimated) | n/a (no official distilled 1.3B try-on model found) | ≈ 8-12 GB for base 1.3B T2V; try-on conditioning adds more (not measured) |
| VACE-1.3B, 480x832, 50 steps + CFG | ≈ 60-75 s | ≈ 2.1-2.6 min / $0.15-0.19 | ≈ 1.2-1.6 min / $0.08-0.12 | — | — | 8.19 GB (T2V-1.3B, offload) |
| 14B Wan family (VACE-14B, Phantom-14B, Wan-Animate-14B, Wan2.2 A14B), 480x832, 40 steps + CFG | ≈ 370-460 s (VACE overhead included) | ≈ 13-16 min / **$0.93-1.15** | ≈ 6-8 min / $0.42-0.57 | ≈ 4-5 min / $0.27-0.34 | ≈ 30-40 s / ≈ $0.04-0.05 | 71 GB official BF16 (I2V-14B); 35 GB FP8 |
| Same, 624x832, 40 steps + CFG | ≈ 500-620 s | ≈ 17-22 min / $1.25-1.55 | ≈ 8-11 min / $0.55-0.78 | ≈ 5-7 min / $0.37-0.52 | ≈ 45-55 s / ≈ $0.06 | ≈ 75-80 GB BF16 (tight; inferred); ≈ 40 GB FP8 |
| MagicTryOn-14B, 624x832, 20 steps (paper default) | ≈ 90-300 s (wide: CFG use unknown, see section 2) | ≈ 3-11 min / $0.22-0.75 | ≈ 1.5-5 min / $0.11-0.38 | — | MagicTryOn-Turbo: ≈ 5-15 s / < $0.02 | 51.5 GB (H20, 64 frames); Turbo 21.3 GB |
| 14B Wan family, 720x1280, 40 steps + CFG | ≈ 975-1150 s | ≈ 34-40 min / **$2.45-2.90** | ≈ 15-20 min / $1.10-1.45 | ≈ 12-14 min / $0.87-1.03 | ≈ 95-110 s / ≈ $0.12-0.13 | 81 GB official (does not fit H100 in BF16); 43 GB FP8 |
| HunyuanVideo-13B (HunyuanCustom-type), 720p, 50 steps | 1904 s per 129 frames (GPU unspecified) | ≈ 65-70 min / ≈ $4.6-4.8 (10 s at 24 fps ≈ 2 windows of 129 frames; if H100-class) | ≈ 33 min / ≈ $2.4 (cache ≈ 2x, inferred) | — | — | 60 GB (720p, 129 frames); −10 GB FP8 |
| LTXV-13B distilled (V2V + pose/depth IC-LoRA), ≈ 704p | ≈ 10 s per HD clip (H100 claim) | ≈ 0.5-1 min / ≈ $0.04-0.07 | — | — | (already distilled) | not stated |

Key readings:
- With the $30/month Starter credit and GPU time only, the 1.3B engine allows roughly 300-600 clips per month. An un-accelerated 14B model at 480-624p allows about 20-30 clips per month. A 14B model with safe acceleration allows about 40-70. 720p 14B allows about 10 un-accelerated or about 25-35 with FP8 + cache. Cold starts reduce all of these.
- Wall-clock: a 14B model at 480-624p with safe acceleration takes about 6-11 min on 1 H100, or about 2-3 min on 4xH100 for about the same cost (section 4). The 1.3B engine stays around 1 min on one GPU.
- On a 1x H100, moving from 1.3B to 14B multiplies per-clip cost by about 10-20x at the same resolution and steps. Going from 624x832 to 720x1280 multiplies cost by about 2x more.
- The biggest uncertainty is MagicTryOn-14B's per-step cost on an H100 (paper timing on an H20 against Wan-based scaling). One timed run on Modal would settle it.

### Gaps
- Every row is an extrapolation. There are no published H100 numbers for VACE, MagicTryOn, Phantom or Wan-Animate at 81 frames and 480-720p. The official Wan per-GPU tables (images) might tighten the 14B rows if transcribed by hand.
- The cost of temporal stitching between windows (overlap frames, blending), and quality of single-pass 161-frame generation against windowed generation, are not covered by any source found.
- No numbers were found for CogVideoX-based editors, Wan2.2 TI2V-5B with an editing or control head, or HunyuanVideo-1.5 used for video editing.
