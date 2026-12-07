# Compute cost of diffusion-based try-on and image editing, and the limits of on-device (phone) diffusion

Scope note: research done 2026-12-07. Each finding below was checked against a primary page (arXiv abstract/HTML, official model card, GitHub README, or vendor blog/press release) unless it is marked **[UNVERIFIED]**. arXiv DOIs follow the standard pattern 10.48550/arXiv.<id>. Numbers are paraphrased from the sources. "Project measurement" means a figure from the thesis brief, not from a published source.

## Q1. Model size, VRAM, steps and per-image time of diffusion try-on and editing models (with the GPU used)

### Takeaway
Current diffusion try-on models have about 0.9 to 17 billion parameters and need 4 to 35 GB of GPU memory. Even on a single NVIDIA A100 or H100 they take about 1 to 12 s per 1024x768 image at 20 steps. General image editors are bigger still: FLUX.1 Kontext [dev] has 12B parameters, and FLUX.2 [dev] has 32B and needs more than 80 GB of VRAM in bf16 without offloading. No published try-on model reaches even one image per second at full quality on an H100, let alone many frames per second.

### Cited Findings
**Head-to-head efficiency table on an H100 (best single source for the thesis)**
- FastFit's Table 1 times each model on a single NVIDIA H100 at 20 denoising steps with classifier-free guidance, averaged over 100 runs. The paper evaluates all datasets at 1024x768. Results (parameters / time per image / memory):
  - Any2AnyTryon: 16,786.78M / 12.19 s / 35,218 MB
  - PromptDresser: 6,011.03M / 4.29 s / 17,364 MB
  - FitDiT: 5,870.80M / 2.00 s / 15,992 MB
  - Leffa: 1,802.72M / 3.32 s / 7,996 MB
  - IDM-VTON: 7,086.91M / 2.76 s / 19,072 MB
  - OOTDiffusion: 2,229.73M / 1.93 s / 10,154 MB
  - CatVTON: 899.06M / 2.10 s / 5,500 MB
  - FastFit (the authors' accelerated model): 904.86M / 1.16 s / 6,944 MB

  — [Chong et al., FastFit, arXiv 2508.20586](https://arxiv.org/html/2508.20586v1)

**CatVTON paper (parameters and memory of earlier try-on models)**
- CatVTON's Table 3 breaks each model into parts and lists total parameters, trainable parameters and memory:
  - OOTDiffusion: 2,191.42M total, 1,719.05M trainable, 10.20 GB
  - IDM-VTON: 6,238.47M total, 2,871.09M trainable, 26.04 GB. It has two SDXL-sized UNets of 2,567M each.
  - StableVITON: 1,607.97M total, 500.73M trainable, 7.87 GB
  - StableGarment: 2,248.97M total, 11.60 GB
  - MV-VTON: 1,620.71M total, 7.92 GB
  - CatVTON: 899.06M total, 49.57M trainable, 4.00 GB

  — [Chong et al., CatVTON, arXiv 2407.15886](https://arxiv.org/html/2407.15886)
- CatVTON's Table 2 reports inference time on a single NVIDIA A100 (batch size 1, average of 10 runs). As extracted, it gives these times at 512x384 and 1024x768:
  - CatVTON: 2.58 s and 9.25 s
  - OOTDiffusion: 4.76 s and 36.23 s
  - IDM-VTON: 12.96 s and 17.32 s
  - StableVITON: 12.17 s and 36.10 s

  The paper also reports about 974 GFLOPs for CatVTON's UNet. **Caution:** the column headers of this table came out garbled in extraction, so the mapping of numbers to columns is uncertain. Prefer the FastFit H100 table for times. — [CatVTON, arXiv 2407.15886](https://arxiv.org/html/2407.15886)
- CatVTON was trained on 8x NVIDIA A800 (80 GB) GPUs. — [CatVTON, arXiv 2407.15886](https://arxiv.org/html/2407.15886)

**FASHN VTON v1.5 (the model the project tried live)**
- Specs from the official model card:
  - About 972M parameters (the card's metadata rounds this to 1.0B).
  - An MMDiT that works in pixel space.
  - Output of 576x864.
  - Default 30 sampling steps (20 = "fast", 50 = "quality").
  - About 5 s per image on an NVIDIA H100.
  - About 8 GB of VRAM; a dedicated GPU (Ampere or newer) is recommended.
  - Apache-2.0 licence.

  — [FASHN AI, FASHN VTON v1.5 model card](https://huggingface.co/fashn-ai/fashn-vton-1.5)

**FLUX.2 [dev] (the project's photo engine)**
- FLUX.2 [dev] is a 32-billion-parameter rectified-flow transformer. The example code uses 50 steps and notes that 28 steps is a good trade-off. It ships under a non-commercial licence, and a 4-bit bitsandbytes build is offered for smaller GPUs. — [Black Forest Labs, FLUX.2-dev model card](https://huggingface.co/black-forest-labs/FLUX.2-dev)
- Memory figures from Hugging Face's Diffusers blog post (25 Nov 2025):
  - The model uses Mistral Small 3.1 as its single text encoder.
  - Without offloading it needs more than 80 GB of VRAM.
  - With CPU offloading it uses about 62 GB on an H100.
  - A 4-bit DiT plus text encoder needs about 20 GB of free VRAM.
  - Group offloading brings VRAM down to 8 GB, but needs 32 GB of system RAM.
  - The post gives no inference time.

  — [Xu et al., Hugging Face blog on FLUX.2](https://huggingface.co/blog/flux-2)

**FLUX.1 Kontext (image editing)**
- FLUX.1 Kontext [dev] is a 12B diffusion transformer. The paper reports about 3–5 s per 1024x1024 image for both text-to-image and image-to-image, but the text does not name the hardware or step count. — [Black Forest Labs, FLUX.1 Kontext, arXiv 2506.15742](https://arxiv.org/html/2506.15742)

**Project measurements (from the brief, not published)**
- FLUX.2 [dev] on one H100 takes about 60–75 s per view at 28 steps.
- FASHN VTON v1.5 on one H100 at 8 steps gives about 1 frame per second.

### Inferences
- **The project's ~1 fps live result matches the vendor figure.** FASHN's card gives about 5 s for 30 steps on an H100, or about 0.17 s per step. Eight steps is then about 1.3 s, roughly 0.75 fps, before any pre- or post-processing. So ~1 fps on an H100 is about the ceiling for this model at 8 steps, not a tuning failure.
- **No model reaches one image per second, even on an H100.**
  - Across the eight models in FastFit's table, the best is 1.16 s per image (FastFit itself), or about 0.86 images per second.
  - The most popular open model, IDM-VTON, takes 2.76 s.
  - "Live" try-on at 15–30 fps would need a 15–35x speed-up even on a data-centre GPU, before any move to a phone.
- **Memory alone rules out a phone.**
  - Try-on memory needs (about 4–35 GB of GPU memory) are close to or above the total RAM of a typical phone.
  - FLUX.2 [dev] needs more than 80 GB in bf16. Its 32B weights are about 64 GB at 2 bytes per weight, or about 16 GB even at 4 bits — more than a mid-range phone's whole RAM. This is arithmetic, not a published figure.
- **Data-centre timings are lower bounds.** The A100 (CatVTON) and H100 (FastFit, FASHN) are data-centre accelerators, and every published timing above was taken on one of them.

### Gaps
- IDM-VTON, OOTDiffusion, StableVITON and Leffa: I did not re-open their own papers or READMEs. Their parameter, memory and time figures here come from the CatVTON and FastFit comparison tables, which are third-party (same research group) but measured under one setup.
- Venues below are from background knowledge, not checked on the venue sites — **[UNVERIFIED]**:
  - IDM-VTON: ECCV 2024
  - OOTDiffusion: AAAI 2025
  - StableVITON: CVPR 2024
  - Leffa: CVPR 2025
  - CatVTON: ICLR 2025
- No official per-image time for FLUX.2 [dev] was found. The model card and Diffusers blog give memory but not latency, so the project's own 60–75 s figure is the main evidence.
- Mistral Small 3.1's size (24B) is from background knowledge. The Diffusers post names the encoder but not its size — **[UNVERIFIED]**.
- The FLUX.1 Kontext latency figure (3–5 s) gives no hardware in the text. The figure with per-model latencies could not be read as text.

### IEEE references for this section
- [1] Z. Chong, Y. Lei, S. Zhang, Z. He, Z. Wang, X. Zhang, X. Dong, Y. Wu, D. Jiang, and X. Liang, "FastFit: Accelerating multi-reference virtual try-on via cacheable diffusion models," arXiv:2508.20586, 2025. doi: 10.48550/arXiv.2508.20586.
  - Supports: 1.16–12.19 s per image on a single H100, 20 steps, 1024x768; 5.5–35 GB of memory.
- [2] Z. Chong, X. Dong, H. Li, S. Zhang, W. Zhang, X. Zhang, H. Zhao, D. Jiang, and X. Liang, "CatVTON: Concatenation is all you need for virtual try-on with diffusion models," arXiv:2407.15886, 2024 (v2 Feb. 2025; venue ICLR 2025 [UNVERIFIED]). doi: 10.48550/arXiv.2407.15886.
  - Supports: parameters of 0.9–6.2B and 4–26 GB of memory for try-on models; times measured on an A100.
- [3] FASHN AI (D. Bochman and A. Bochman), "FASHN VTON v1.5," Hugging Face model card, 2026. [Online]. Available: https://huggingface.co/fashn-ai/fashn-vton-1.5
  - Supports: 972M parameters, about 5 s per 576x864 image at 30 steps on an H100, about 8 GB of VRAM.
- [4] Black Forest Labs, "FLUX.2 [dev]," Hugging Face model card, 2025. [Online]. Available: https://huggingface.co/black-forest-labs/FLUX.2-dev
  - Supports: 32B parameters; 50 steps by default, 28 as a trade-off.
- [5] Y. Xu, D. Gu, S. Paul, A. Somoza, D. Nair, A. R. Gosthipaty, L. Tsaban, and Apolinário, Hugging Face blog post on FLUX.2 in Diffusers, Nov. 25, 2025. [Online]. Available: https://huggingface.co/blog/flux-2 (exact post title not captured).
  - Supports: more than 80 GB of VRAM without offloading; about 62 GB on an H100 with CPU offload; about 20 GB at 4 bits.
- [6] Black Forest Labs, S. Batifol et al., "FLUX.1 Kontext: Flow matching for in-context image generation and editing in latent space," arXiv:2506.15742, 2025. doi: 10.48550/arXiv.2506.15742.
  - Supports: a 12B editing model; about 3–5 s per 1024x1024 image (hardware not stated).
- Background (not opened in this pass; use the arXiv IDs to check):
  - Y. Choi et al., "Improving diffusion models for authentic virtual try-on in the wild" (IDM-VTON), arXiv:2403.05139.
  - Y. Xu et al., "OOTDiffusion: Outfitting fusion based latent diffusion for controllable virtual try-on," arXiv:2403.01779.
  - J. Kim et al., "StableVITON: Learning semantic correspondence with latent diffusion model for virtual try-on," arXiv:2312.01725.
  - Z. Zhou et al., "Learning flow fields in attention for controllable person image generation" (Leffa), arXiv:2412.08486.

  **[UNVERIFIED author lists/titles from memory]**

## Q2. On-device diffusion benchmarks (Google, Snap, Qualcomm, Apple, MediaTek): resolution, steps, latency, chip; any try-on? any mid-range chip?

### Takeaway
Every published on-device diffusion result is plain text-to-image at 512x512 (SDXL on iPhone: 768x768) on a flagship chip. Even then it takes about 0.2–15 s per image. The sub-second results need a heavily slimmed (<400M parameters) or step-distilled model. None of these demonstrations is virtual try-on. The only mid-range claim found (MediaTek Dimensity 8300, an upper-mid-range chip with a dedicated APU) gives no timing. The Helio G99's official page lists no AI processor (APU/NPU) at all.

### Cited Findings
**Google MobileDiffusion**
- The model has under 400M parameters (UNet 386M) and makes 512x512 images. On an iPhone 15 Pro (the only device reported), the paper's Table 4 gives these full-pipeline times:

  | Model | Steps | Total time | UNet time per step |
  |---|---|---|---|
  | Stable Diffusion 1.5 | 20 | 7,429 ms | 357 ms |
  | SnapFusion | 8 | 1,740 ms | — |
  | MobileDiffusion | 1 | 238 ms | 142 ms |

  For comparison, the paper lists UNet sizes of 862M for SD 1.4/1.5 and 2,600M for SDXL. — [Zhao et al., MobileDiffusion, arXiv 2311.16567](https://arxiv.org/html/2311.16567)
- Google's blog post (31 Jan 2024) calls MobileDiffusion a 520M-parameter model. That count includes the 125M CLIP text encoder; the paper counts under 400M, which appears to be the UNet-centred figure. The blog says it makes a 512x512 image in about half a second on premium iOS and Android devices, using one-step DiffusionGAN sampling. It mentions only text-to-image, not try-on or editing. — [Zhao & Hou, Google Research Blog](https://research.google/blog/mobilediffusion-rapid-text-to-image-generation-on-device/)

**Snap SnapFusion**
- SnapFusion is a text-to-image model with 8 denoising steps. It runs on mobile devices in under 2 seconds (NeurIPS 2023).
  - The authors say text-to-image diffusion normally needs high-end GPUs or cloud inference, which is costly and raises privacy concerns.
  - The abstract and project page do not name the phone.
  - MobileDiffusion's own measurement puts SnapFusion at 1.74 s on an iPhone 15 Pro.

  — [Li et al., SnapFusion, arXiv 2306.00980](https://arxiv.org/abs/2306.00980); [project page](https://snap-research.github.io/SnapFusion/)

**Qualcomm (Snapdragon flagships)**
- February 2023: Stable Diffusion v1.5 (over 1B parameters), quantised to INT8 with AIMET, ran on a Snapdragon 8 Gen 2 Android phone. It made a 512x512 image in under 15 s at 20 steps. — [Asghar & Hou, Qualcomm OnQ, 23 Feb 2023](https://www.qualcomm.com/news/onq/2023/02/worlds-first-on-device-demonstration-of-stable-diffusion-on-android)
- October/November 2023: on Snapdragon 8 Gen 3, Qualcomm demonstrated Stable Diffusion in under one second.
  - This took knowledge distillation into a smaller UNet (with pruned attention blocks), guidance conditioning and step distillation.
  - Qualcomm claims about a 9x speed-up over baseline SD on the same phone, and over 25x versus its MWC 2023 result.
  - The post gives no resolution or step count for the fast model.

  — [Soriaga, Qualcomm OnQ, "Accelerating generative AI at the edge," 6 Nov 2023](https://www.qualcomm.com/news/onq/2023/11/accelerating-generative-ai-at-the-edge)

**Apple Core ML Stable Diffusion (official GitHub benchmarks)**
- SD 2.1-base, 512x512, 20 steps, 6-bit weights on CPU+Neural Engine. End-to-end time:

  | Device | Chip | Time |
  |---|---|---|
  | iPhone 12 mini | A14 | 18.5 s |
  | iPhone 12 Pro Max | A14 | 15.4 s |
  | iPhone 13 | A15 | 10.8 s |
  | iPhone 14 Pro Max | A16 | 7.9 s |
  | iPad Pro | M2 | 7.0 s |

  — [Apple, ml-stable-diffusion](https://github.com/apple/ml-stable-diffusion)
- SDXL base, 768x768 (reduced from 1024 for iOS), 20 steps, UNet compressed to about 4 bits. End-to-end time:

  | Device | Time |
  |---|---|
  | iPhone 12 Pro | 116 s |
  | iPhone 13 Pro Max | 86 s |
  | iPhone 14 Pro Max | 77 s |
  | iPhone 15 Pro Max | 31 s |

  The minimum hardware is an A14 iPhone or an M1 Mac/iPad. Peak memory of the Swift package can exceed 2 GB, and 4-bit compression is strongly recommended on iOS. — [Apple, ml-stable-diffusion](https://github.com/apple/ml-stable-diffusion)

**MediaTek**
- The flagship Dimensity 9300 (TSMC 4 nm, announced 6 Nov 2023) has the APU 790. MediaTek claims Stable Diffusion image generation in about one second, using INT4 mixed precision and NeuroPilot memory compression. The press release gives no resolution, steps or model variant. — [MediaTek press release, 6 Nov 2023](https://www.mediatek.com/press-room/mediateks-new-all-big-core-design-for-flagship-dimensity-9300-chipset-maximizes-smartphone-performance-and-efficiency)
- The official Helio G99 product page lists:
  - TSMC 6 nm (N6).
  - 2x Cortex-A76 at up to 2.2 GHz and 6x Cortex-A55 at up to 2.0 GHz.
  - Arm Mali-G57 MC2 GPU.
  - LPDDR4X memory (4266 Mbps) and UFS 2.2 storage.
  - No APU/NPU and no TOPS figure. — [MediaTek, Helio G99 product page](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99)
- **[UNVERIFIED — search snippets only]** The Dimensity 8300 (announced 21 Nov 2023) is described as MediaTek's first upper-mid-range chip with on-device generative AI. Its APU 780 is said to support Stable Diffusion and LLMs up to about 10B parameters, but no image-generation time was published. — [GSMArena](https://www.gsmarena.com/mediatek_dimensity_8300_brings_armv9_cpu_60_faster_gpu_and_generative_ai_capabilities_-news-60651.php); [MediaTek press release](https://www.mediatek.com/press-room/mediateks-new-dimensity-8300-chipset-redefines-premium-experiences-in-5g-smartphones) (not opened)
- **[UNVERIFIED — search snippet only]** At MWC 2024, MediaTek reportedly showed SDXL Turbo making images in near real time, fully on-device, on a Dimensity 9300 prototype phone. No resolution or frame rate was confirmed. — [Android Authority hands-on](https://androidauthority.com/mediatek-realtime-ai-image-generation-hands-on-3421211)

### Inferences
- **The best published on-phone results are far from live try-on.**
  - The fastest verified one is MobileDiffusion at 238 ms, or about 4 images per second, on an iPhone 15 Pro (A17 Pro, a flagship chip with a Neural Engine).
  - It uses a sub-400M model, one step and 512x512 text-to-image.
  - That is still well short of 15–30 fps, and it is not try-on. Try-on adds a garment image, a person image and a mask as conditions, and usually runs at 1024x768.
- **Full-size models on phones take seconds to minutes per image.** Standard SD 1.5 at 20 steps took about 7.4 s on an iPhone 15 Pro. SDXL (the backbone of IDM-VTON) took 31–116 s per 768x768 image even on Pro iPhones. Try-on models of similar size to SD 1.5 (CatVTON, about 0.9B) or larger (IDM-VTON, about 6–7B, SDXL-based) would be in or beyond this range on phones.
- **Every on-device result relied on a flagship chip with a dedicated AI accelerator.** Those are the Apple Neural Engine, Qualcomm's Hexagon NPU in the 8 Gen 2/3, and MediaTek's APU 790. Each also needed heavy model surgery: INT8/INT4 or 6-bit/4-bit quantisation, pruning, and step or adversarial distillation. The Helio G99 has no listed NPU/APU, and only a 2-core Mali-G57 GPU and LPDDR4X memory.
- **Rough bandwidth estimate (arithmetic, not a published figure).** If LPDDR4X at 4266 Mbps runs on a 32-bit bus, peak bandwidth is about 17 GB/s; the bus width is not stated on the page. Simply streaming 1–2 GB of FP16 try-on weights once per denoising step would then take about 0.06–0.12 s per step, before any arithmetic.
- **No vendor has published a diffusion demo on a Helio-class chip,** and no on-device demo found is for try-on.

### Gaps
- No published benchmark of any diffusion model on a Helio G99, or on any phone without an NPU/APU, was found.
- No published on-device diffusion virtual try-on benchmark (any chip) was found.
- Qualcomm's and MediaTek's sub-second figures are vendor claims without independent tests. Their resolution, step count and model variant are not disclosed.
- A widely repeated "0.6 s on Snapdragon 8 Gen 3" figure could not be tied to a primary Qualcomm source — **[UNVERIFIED]**.
- The SnapFusion device (often reported as iPhone 14 Pro) is not named on the abstract or project page. It is likely in the full paper — **[UNVERIFIED]**.
- MobileDiffusion's venue (often cited as ECCV 2024) is **[UNVERIFIED]**. The Helio G99 launch date (May 2022, from memory) is **[UNVERIFIED]**.

### IEEE references for this section
- [7] Y. Zhao, Y. Xu, Z. Xiao, H. Jia, and T. Hou, "MobileDiffusion: Instant text-to-image generation on mobile devices," arXiv:2311.16567, 2023 (rev. 2024). doi: 10.48550/arXiv.2311.16567.
  - Supports: on an iPhone 15 Pro at 512x512, SD 1.5 takes 7.43 s (20 steps), SnapFusion 1.74 s (8 steps) and MobileDiffusion 0.238 s (1 step).
- [8] Y. Zhao and T. Hou, "MobileDiffusion: Rapid text-to-image generation on-device," Google Research Blog, Jan. 31, 2024. [Online]. Available: https://research.google/blog/mobilediffusion-rapid-text-to-image-generation-on-device/
  - Supports: 520M parameters, about 0.5 s per 512x512 image on premium phones; text-to-image only.
- [9] Y. Li, H. Wang, Q. Jin, J. Hu, P. Chemerys, Y. Fu, Y. Wang, S. Tulyakov, and J. Ren, "SnapFusion: Text-to-image diffusion model on mobile devices within two seconds," in Proc. NeurIPS, 2023. arXiv:2306.00980. doi: 10.48550/arXiv.2306.00980.
  - Supports: under 2 s with 8 steps on a phone; the authors note diffusion normally needs high-end GPUs or the cloud.
- [10] Z. Asghar and J. Hou, "World's first on-device demonstration of Stable Diffusion on Android," Qualcomm OnQ Blog, Feb. 23, 2023 (title reconstructed from the URL slug). [Online]. Available: https://www.qualcomm.com/news/onq/2023/02/worlds-first-on-device-demonstration-of-stable-diffusion-on-android
  - Supports: SD 1.5 at INT8, 512x512, 20 steps, under 15 s on Snapdragon 8 Gen 2.
- [11] J. Soriaga, "Accelerating generative AI at the edge," Qualcomm OnQ Blog, Nov. 6, 2023. [Online]. Available: https://www.qualcomm.com/news/onq/2023/11/accelerating-generative-ai-at-the-edge
  - Supports: under 1 s on Snapdragon 8 Gen 3, only after distillation and step distillation.
- [12] Apple Inc., "Core ML Stable Diffusion (ml-stable-diffusion)," GitHub repository, benchmarks dated 2023. [Online]. Available: https://github.com/apple/ml-stable-diffusion
  - Supports: SD 2.1 at 512x512 and 20 steps takes 7.9–18.5 s on iPhones; SDXL at 768x768 takes 31–116 s on Pro iPhones.
- [13] MediaTek Inc., "MediaTek's new all big core design for flagship Dimensity 9300 chipset maximizes smartphone performance and efficiency," press release, Nov. 6, 2023. [Online]. Available: https://www.mediatek.com/press-room/mediateks-new-all-big-core-design-for-flagship-dimensity-9300-chipset-maximizes-smartphone-performance-and-efficiency
  - Supports: about 1 s SD claim on a flagship 4 nm APU 790 with INT4.
- [14] MediaTek Inc., "MediaTek Helio G99," product page. [Online]. Available: https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99 (accessed Dec. 7, 2026).
  - Supports: 6 nm, A76/A55 CPU, Mali-G57 MC2, LPDDR4X, no APU/NPU listed.

## Q3. Distilled / one-step / real-time diffusion (LCM, SDXL-Turbo, ADD, StreamDiffusion) and "real-time diffusion try-on" claims: frame rates and hardware

### Takeaway
Distillation does bring diffusion to interactive rates, but only on desktop or data-centre GPUs:
- SDXL-Turbo makes a 512x512 image in about 207 ms on an A100.
- StreamDiffusion reaches about 91 fps image-to-image on an RTX 4090.

The one real-time diffusion try-on system found (LiveMirror, Nov 2026) needs an RTX 4080 (16 GB). Even then it generates only about 2–2.7 try-on keyframes per second at 384x512, and fills the 25 fps display by warping old keyframes with optical flow. No real-time diffusion try-on on a phone was found.

### Cited Findings
- **SDXL-Turbo (Adversarial Diffusion Distillation)**
  - One step instead of 50.
  - 512x512 in about 207 ms end to end (prompt encoding, one denoising step and decoding, fp16) on an NVIDIA A100; one UNet pass is 67 ms.
  - The comparisons were against LCM-XL at 4 steps and SDXL at 50 steps.
  - Stability AI announcement, 28 Nov 2023. — [Stability AI, SDXL Turbo](http://stability.ai/news-updates/stability-ai-sdxl-turbo)
- **StreamDiffusion** reaches up to 91.07 fps image-to-image on one RTX 4090. It reports energy savings of 2.39x on an RTX 3060 and 1.99x on an RTX 4090. The abstract does not give model, steps or resolution. — [Kodaira et al., StreamDiffusion, arXiv 2312.12491](https://arxiv.org/abs/2312.12491)
- **LiveMirror (arXiv preprint, 23 Nov 2026)**
  - Model: built on CatVTON, a Stable Diffusion 1.5 inpainting UNet (49.6M trainable parameters).
  - Steps: 6 LCM-LoRA steps without guidance in the shipped system; Table 3's latency budget assumes 4 steps.
  - Hardware: a single NVIDIA RTX 4080 (16 GB).
  - Generation: on a 384x512 person crop from a 1280x720 camera.
  - Keyframe time: 370–490 ms each, or about 2–2.7 try-ons per second.
  - Display: 25 fps at 720p, made by warping the latest keyframe to each camera frame with CPU optical flow (DIS) and cross-fading new keyframes. Generation runs asynchronously.
  - Phones and edge devices are not discussed.

  — [Rout & Sabut, LiveMirror, arXiv 2611.30461](https://arxiv.org/html/2611.30461)
- **MagicTryOn-Turbo** (video) uses DMD distillation down to 4 steps. The authors call this real-time but give no frame rate. Their measured time is 6.69 s for a 64-frame, 624x832 clip on one NVIDIA H20 (96 GB), with a 21.3 GB peak. — [Li et al., MagicTryOn, arXiv 2505.21325](https://arxiv.org/html/2505.21325v3)
- **FastFit** (2025), the fastest try-on in its own H100 comparison, still takes 1.16 s per image at 20 steps. — [FastFit, arXiv 2508.20586](https://arxiv.org/html/2508.20586v1)

### Inferences
- **"Real-time" diffusion has so far meant a desktop or data-centre GPU, a small or distilled model, and low resolution.** SDXL-Turbo at 512x512 ran on an A100; StreamDiffusion ran on an RTX 4090; LiveMirror ran on an RTX 4080 at 384x512.
- **The phone gap is large.** All three GPUs have far more compute, memory bandwidth and power budget than a Helio G99's Mali-G57 MC2. That is a general hardware fact; exact TFLOPS were not gathered here.
- **LiveMirror supports, rather than contradicts, the thesis claim.**
  - It shows that even a strongly optimised SD1.5-class try-on (about 0.9B parameters, 4–6 steps, 384x512) generates only about 2–2.7 new images per second on a 16 GB desktop GPU.
  - Its smooth 25 fps comes from warping old results, not from generating every frame.
  - This is consistent with the project's ~1 fps from FASHN VTON v1.5 at 8 steps on an H100, at a higher resolution (576x864) with a pixel-space transformer.
- **Distilled video try-on stays offline on a big GPU.** MagicTryOn-Turbo's 6.69 s for 64 frames works out to about 9.6 frames per second of compute. That is still offline batch work on a 96 GB data-centre GPU (H20), not a streaming live camera feed.

### Gaps
- I did not open the LCM paper or the ADD paper; their fps and GPU figures are not included.
  - S. Luo et al., "Latent consistency models," arXiv:2310.04378 — **[UNVERIFIED]**.
  - A. Sauer et al., "Adversarial diffusion distillation," arXiv:2311.17042 — **[UNVERIFIED]**.
- StreamDiffusion's model, steps and resolution for the 91 fps figure are not in the abstract. The full paper reportedly uses SD-Turbo at 1 step and 512x512 — **[UNVERIFIED]**.
- HQ-RTVF (IJACSA vol. 17, no. 2, 2026) reportedly claims 60 fps with 4.2 GB of GPU memory. It was seen only in a search snippet; whether it is diffusion-based and which GPU it used are unknown — **[UNVERIFIED]**. [PDF link](https://thesai.org/Downloads/Volume17No2/Paper_91-HQ_RTVF_High_Quality_Real_Time_Virtual_Try_On_Fitting.pdf)
- LiveMirror is a preprint posted two weeks before this research and is not peer-reviewed.

### IEEE references for this section
- [15] Stability AI, "Introducing SDXL Turbo: A real-time text-to-image generation model," Nov. 28, 2023 (title from memory [UNVERIFIED]). [Online]. Available: https://stability.ai/news-updates/stability-ai-sdxl-turbo
  - Supports: 1 step, 512x512, 207 ms on an A100.
- [16] A. Kodaira, C. Xu, T. Hazama, T. Yoshimoto, K. Ohno, S. Mitsuhori, S. Sugano, H. Cho, Z. Liu, M. Tomizuka, and K. Keutzer, "StreamDiffusion: A pipeline-level solution for real-time interactive generation," arXiv:2312.12491, 2023. doi: 10.48550/arXiv.2312.12491.
  - Supports: 91.07 fps image-to-image needs an RTX 4090.
- [17] J. J. Rout and S. K. Sabut, "LiveMirror: Real-time diffusion virtual try-on on a consumer GPU and its self-supervised adaptation to Indian ethnic wear," arXiv:2611.30461, Nov. 2026. doi: 10.48550/arXiv.2611.30461.
  - Supports: real-time try-on needs an RTX 4080 16 GB; 370–490 ms per keyframe at 384x512; 25 fps only via optical-flow warping.

## Q4. Evidence that video diffusion models (Wan2.1, VACE, MagicTryOn) need large GPUs and minutes per clip

### Takeaway
Video diffusion try-on and editing take minutes per short clip and 20–60 GB of GPU memory, even on a data-centre GPU:
- MagicTryOn (14B, Wan2.1-based) takes about 345 s and 51.5 GB for a 64-frame 624x832 clip on an NVIDIA H20.
- Wan2.1-I2V takes about 360 s and 56.6 GB for the same clip.
- Even the smallest Wan2.1 model (1.3B) needs about 8.2 GB of VRAM and about 4 minutes for a 5-second 480p clip on an RTX 4090.

### Cited Findings
- **Wan2.1**
  - Released in 1.3B (480p) and 14B (480p and 720p) sizes.
  - The 1.3B text-to-video model needs 8.19 GB of VRAM and makes a 5-second 480p video in about 4 minutes on an RTX 4090 (no quantisation).
  - The 14B models sample 40–50 steps. Their single-GPU runs need model offloading, and the README's benchmark table uses 8-GPU multi-GPU settings. The table itself is an image and was not extracted.

  — [Wan-Video/Wan2.1 GitHub](https://github.com/Wan-Video/Wan2.1); [Team Wan, arXiv 2503.20314](https://arxiv.org/abs/2503.20314)
- **Wan2.1-VACE** (all-in-one video creation and editing, released 14 May 2025) comes in 1.3B (480p) and 14B (480p/720p) versions. Its technical report is arXiv 2503.07598. — [Wan-Video/Wan2.1 GitHub](https://github.com/Wan-Video/Wan2.1)
- **MagicTryOn**
  - Backbone: Wan2.1-I2V-14B.
  - Training: 8x NVIDIA H20 (96 GB) GPUs, 45K iterations, 49-frame clips.
  - Inference on one H20 for a 64-frame, 624x832 video (time / peak memory):

    | Model | Steps | Time | Peak memory |
    |---|---|---|---|
    | MagicTryOn | 20 | 345.3 s | 51.51 GB |
    | MagicTryOn-Turbo | 4 | 6.69 s | 21.32 GB |
    | CatV2TON | — | 209.1 s | 27.66 GB |
    | ViViD | — | 204.2 s | 62.59 GB |
    | Wan2.1-I2V | — | 359.6 s | 56.55 GB |

  — [Li et al., MagicTryOn, arXiv 2505.21325](https://arxiv.org/html/2505.21325v3); [GitHub](https://github.com/vivoCameraResearch/Magic-TryOn)

### Inferences
- **About 5.4 s of H20 time per output frame.** Full-quality MagicTryOn needs about 5.8 minutes for a 64-frame clip (345.3 s / 64 frames), plus more than 50 GB of GPU memory. That is above the total RAM of any phone, and two orders of magnitude from live.
- **The project's VACE-based outfit video is in the same compute class.** It uses Wan-family models, which by the Wan README's own numbers mean minutes per clip and 8 GB of VRAM at the smallest (1.3B) size.
- **The only fast video try-on still needs a data-centre GPU.** MagicTryOn-Turbo runs at about 9.6 frames per second of compute, but only offline on a 96 GB H20 with a 21 GB peak. It was not shown streaming from a camera.

### Gaps
- The Wan2.1 computational-efficiency table (GPU types, counts, times, peak memory for 14B at 720p) is an image in the README and could not be read as text. The 14B per-clip times are therefore not quoted here.
- The VACE paper (arXiv 2503.07598) was not opened, so its training and inference hardware are not reported. Author list for the reference: Z. Jiang et al. — **[UNVERIFIED]**.
- MagicTryOn's venue: the GitHub citation lists it as an arXiv preprint; no peer-reviewed venue was confirmed.

### IEEE references for this section
- [18] Team Wan, A. Wang, B. Ai, B. Wen et al., "Wan: Open and advanced large-scale video generative models," arXiv:2503.20314, 2025. doi: 10.48550/arXiv.2503.20314. Code: https://github.com/Wan-Video/Wan2.1
  - Supports: the 1.3B model needs 8.19 GB of VRAM and about 4 min per 5 s 480p clip on an RTX 4090; the 14B model needs offloading or multiple GPUs.
- [19] Z. Jiang et al., "VACE: All-in-one video creation and editing," arXiv:2503.07598, 2025 (authors and title [UNVERIFIED]). doi: 10.48550/arXiv.2503.07598.
  - Supports: VACE comes as 1.3B and 14B Wan2.1 models (via the Wan2.1 README).
- [20] G. Li, S. Zheng, H. Zhang, J. Chen, J. Luan, B. Ou, L. Zhao, B. Li, and P.-T. Jiang, "MagicTryOn: Harnessing diffusion transformer for garment-preserving video virtual try-on," arXiv:2505.21325, 2025. doi: 10.48550/arXiv.2505.21325.
  - Supports: 345 s and 51.5 GB per 64-frame 624x832 clip on an H20 at 20 steps; Wan2.1-I2V takes 360 s and 56.6 GB; training used 8x H20 96 GB.
