# Phone hardware limits for real-time realistic try-on: Helio G99 vs flagship phone chips vs NVIDIA H100, and thermal throttling

Notes date: 7 Dec 2026. Every web page cited was read during this research unless it is marked **[snippet only]**, meaning only a search-result summary was seen, or **[unverified]**, meaning the detail is from memory or could not be confirmed. Secondary spec databases are marked **[secondary]**.

## Q1. Official Helio G99 specs (and how it compares with recent flagship phone chips)

### Takeaway
The Helio G99 is a 6 nm chip with 2x Cortex-A76 cores at 2.2 GHz, 6x Cortex-A55 cores at 2.0 GHz, a two-core Mali-G57 GPU and LPDDR4X-4266 memory. MediaTek's own product page lists **no dedicated AI processor (APU/NPU)**. Its AI features are camera features only. Flagships from 2023–2024 have 3 nm processes, 12-core GPUs, dedicated NPUs rated around 35 TOPS (Apple), and LPDDR5X at about 2.5x the per-pin memory data rate.

### Cited Findings
**Helio G99 (official, MediaTek):**
- Process: TSMC N6, a 6 nm-class process. — [MediaTek Helio G99](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99)
- CPU: 8 cores. 2x Arm Cortex-A76 up to 2.2 GHz and 6x Arm Cortex-A55 up to 2.0 GHz. — [MediaTek Helio G99](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99)
- GPU: Arm Mali-G57 MC2, meaning two shader cores. — [MediaTek Helio G99](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99)
- Memory: LPDDR4X. The spec table gives the max as 4266 Mbps. The feature text says "up to 2,133MHz", which is the same speed expressed as a clock, because LPDDR transfers twice per clock. Storage is UFS 2.2. — [MediaTek Helio G99](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99)
- AI: the page lists **no APU/NPU and no TOPS figure**. The only AI items are the ISP camera features "AI Face Detection" and AINR (AI noise reduction). — [MediaTek Helio G99](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99)
- Camera, display and video: 3X ISP, up to 108 MP single camera, 32 MP @ 30 fps zero-shutter-lag capture, a 2520x1080 display at up to 120 Hz, and video encoding up to 2K 30 fps / FHD 60 fps. Connectivity is 4G LTE Cat-13 only, with no 5G. — [MediaTek Helio G99](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99)
- The Helio G100 is a near-identical sibling: the same TSMC N6 process, 2x A76 @ 2.2 GHz + 6x A55 @ 2.0 GHz, Mali-G57 MC2, LPDDR4X 4266 Mbps and UFS 2.2. It also has no listed APU/NPU. The main difference is camera support (200 MP). This matters because the G100 appears in AI Benchmark and the G99 does not (see Q3). — [MediaTek Helio G100](https://www.mediatek.com/products/smartphones-2/mediatek-helio-g100)

**Helio G99 GPU throughput and memory bandwidth [secondary: MediaTek and Arm publish no FLOPS or GB/s figures]:**
- Mali-G57 MC2 in the G99: about 128 GFLOPS (FP32) at a 1000 MHz GPU clock. The memory bus is listed as 2x16-bit LPDDR4X-4266, with a max bandwidth of about 17 GB/s. — [FSL Specs, "MediaTek Helio G99 — Full Specifications"](https://fsl-specs.com/mobile-processor/mediatek-helio-g99/) **[secondary; snippet only]**. 91mobiles also lists 128 GFLOPS — [91mobiles](https://www.91mobiles.com/processor/mediatek-helio-g99-pdp) **[secondary; snippet only]**
- The bandwidth figure conflicts between sources. CPU-Monkey gives 34.1 GB/s for the same LPDDR4X-4266, which would require a 64-bit bus. — [CPU-Monkey Helio G99](https://www.cpu-monkey.com/en/cpu-mediatek_helio_g99) **[secondary; snippet only]**. The arithmetic: 4266 MT/s x 32 bit / 8 = 17.1 GB/s, and x 64 bit / 8 = 34.1 GB/s.
- GPU clock also differs between sources: 1000 MHz in one place and "up to 950 MHz" in another, both on FSL Specs **[secondary; snippet only]**.
- An independent check of the 128 GFLOPS figure: a third-party listing gives about 217.6 GFLOPS for a 128-lane Mali-G57 MP4 at 850 MHz. That works out to 32 FP32 lanes per core x 2 FLOPs (fused multiply-add, FMA) per clock. For the MC2 at 1.0 GHz: 2 x 32 x 2 x 1.0 GHz = 128 GFLOPS, which agrees. — [hmc-tech, Mali-G57 MP4](https://hmc-tech.com/gpus/arm-mali-g57-mp4-850mhz-vs-qualcomm-adreno-613) **[secondary; snippet only]**
- Arm describes the Mali-G57 as a mainstream (mid-range) GPU on the Valhall architecture, configurable with 1 to 6 cores, and claims about 30% better performance density than the Mali-G52. — [Arm, Mali-G57 product page](https://www.arm.com/products/silicon-ip-multimedia/gpu/mali-g57) **[snippet only]**

**Recent flagships (official where available):**
- MediaTek Dimensity 9400: 2nd-generation TSMC 3 nm process. CPU is 1x Cortex-X925 up to 3.62 GHz, 3x Cortex-X4 and 4x Cortex-A720. GPU is the 12-core Immortalis-G925 MC12. NPU is the MediaTek NPU 890, for which the page gives no TOPS figure, only relative claims such as 100% faster diffusion generation. Memory is **LPDDR5X up to 10,667 Mbps**, with UFS 4 storage. — [MediaTek Dimensity 9400](https://www.mediatek.com/products/smartphones/mediatek-dimensity-9400)
- Apple A17 Pro (iPhone 15 Pro): Apple calls it the industry's first 3 nm chip. It has a 6-core GPU, and the Neural Engine is "up to 2x faster" than the previous generation. Apple's press release gives **no TOPS number**. — [Apple Newsroom, Sept 2023](https://www.apple.com/newsroom/2023/09/apple-unveils-iphone-15-pro-and-iphone-15-pro-max/)
- Apple A18 Pro: 16-core Neural Engine rated at **35 trillion operations per second**, and 17% more memory bandwidth than the previous chip, per coverage of Apple's September 2024 event. A17 Pro was also rated 35 TOPS. — [TechCrunch, 9 Sep 2024](https://techcrunch.com/2024/09/09/apple-announces-its-new-a18-iphone-chip/) **[secondary; snippet only. Apple's own newsroom wording was not checked]**
- Snapdragon 8 Elite and 8 Gen 3 use the Hexagon NPU, called "HTP Gen 4" and "HTP Gen 3" in AI Benchmark. — [AI Benchmark ranking](https://ai-benchmark.com/ranking_processors.html). The official Qualcomm TOPS and memory specs were not retrieved (see Gaps).

### Inferences
- The G99 has no dedicated neural accelerator that MediaTek advertises. ML inference must therefore run on the CPU or the 2-core Mali GPU. AI Benchmark confirms this: the G99-class chips score through "GPU (Mali-G57 MC2)" (see Q3).
- Memory data rate per pin: Dimensity 9400 at 10,667 Mbps vs G99 at 4,266 Mbps gives about 2.5x. If the flagship uses a 64-bit bus and the G99 a 32-bit bus, the bandwidth gap is about 5x (roughly 85 GB/s vs 17 GB/s). The flagship bus width is an assumption I did not verify.
- GPU: 2 Mali-G57 cores vs 12 Immortalis-G925 cores, which are also a newer architecture at higher clocks. The gap in raw GPU throughput is at least an order of magnitude, but there is no official TFLOPS figure for either chip.

### Gaps
- No official FLOPS figure exists from Arm or MediaTek for the Mali-G57 MC2 as clocked in the G99, and no official memory bandwidth figure exists. The 128 GFLOPS and 17 GB/s figures are secondary and conflict with other sources. Cite them as estimates.
- Qualcomm Snapdragon 8 Gen 3 / 8 Elite official specs (GPU TFLOPS, NPU TOPS, LPDDR5X speed) were not retrieved. Qualcomm generally does not publish TOPS for these chips **[unverified]**. Dimensity 9300 official specs were not retrieved either.
- Apple's own newsroom statement of 35 TOPS for A17 Pro or A18 Pro was not confirmed. The A17 Pro release gives only "2x faster".
- Flagship GPU TFLOPS (Adreno 830, Immortalis-G925, Apple GPU) are not officially published. Only third-party estimates exist, and none were collected here.
- The RAM fitted in the Infinix Hot 40 Pro (8 GB variant?) was not verified in this research. Check the phone's own spec sheet.

### Sources (IEEE-ready)
- [1] MediaTek Inc., "MediaTek Helio G99," product page. [Online]. Available: https://www.mediatek.com/products/smartphones-2/mediatek-helio-g99 (accessed Dec. 7, 2026). Supports: 6 nm, 2x A76 @ 2.2 GHz + 6x A55 @ 2.0 GHz, Mali-G57 MC2, LPDDR4X 4266 Mbps, no APU listed.
- [2] MediaTek Inc., "MediaTek Helio G100," product page. [Online]. Available: https://www.mediatek.com/products/smartphones-2/mediatek-helio-g100 (accessed Dec. 7, 2026). Supports: G100 has the same CPU, GPU and memory as the G99, so AI Benchmark G100 scores serve as a proxy.
- [3] MediaTek Inc., "MediaTek Dimensity 9400," product page. [Online]. Available: https://www.mediatek.com/products/smartphones/mediatek-dimensity-9400 (accessed Dec. 7, 2026). Supports: 3 nm, Immortalis-G925 MC12, NPU 890, LPDDR5X 10,667 Mbps.
- [4] Apple Inc., "Apple unveils iPhone 15 Pro and iPhone 15 Pro Max," Apple Newsroom, Sep. 12, 2023. [Online]. Available: https://www.apple.com/newsroom/2023/09/apple-unveils-iphone-15-pro-and-iphone-15-pro-max/. Supports: A17 Pro is 3 nm, 6-core GPU, Neural Engine up to 2x faster.
- [5] TechCrunch, "Apple announces its new A18 iPhone chip," Sep. 9, 2024. [Online]. Available: https://techcrunch.com/2024/09/09/apple-announces-its-new-a18-iphone-chip/. Supports: A18 Pro 16-core Neural Engine at 35 TOPS **[secondary]**.
- [6] Arm Ltd., "Arm Mali-G57," product page. [Online]. Available: https://www.arm.com/products/silicon-ip-multimedia/gpu/mali-g57. Supports: mainstream Valhall GPU, 1–6 cores **[snippet only]**.
- [7] FSL Specs, "MediaTek Helio G99 — Full Specifications." [Online]. Available: https://fsl-specs.com/mobile-processor/mediatek-helio-g99/. Supports: 128 GFLOPS at 1000 MHz, 2x16-bit bus, about 17 GB/s **[secondary; snippet only]**.

## Q2. Gap to a data-centre GPU (NVIDIA H100) in orders of magnitude

### Takeaway
On NVIDIA's own figures, one H100 SXM provides about 989 TFLOPS of dense BF16 tensor compute, 3.35 TB/s of HBM bandwidth and 80 GB of memory, at up to 700 W. Against the G99's roughly 0.128 TFLOPS FP32 GPU and roughly 17 GB/s of LPDDR4X, that is about 2.7–3.9 orders of magnitude more compute and about 2–2.3 orders of magnitude more memory bandwidth.

### Cited Findings
- NVIDIA H100 SXM, from the current product page: FP32 67 TFLOPS, FP64 34 TFLOPS, **BF16 Tensor Core 1,979 TFLOPS**, FP16 Tensor Core 1,979 TFLOPS, FP8 3,958 TFLOPS and INT8 3,958 TOPS. All the tensor rows carry the footnote "With sparsity". It has **80 GB GPU memory and 3.35 TB/s memory bandwidth**, and max TDP is up to 700 W. H100 NVL (PCIe): BF16 1,671 TFLOPS with sparsity, 94 GB, 3.9 TB/s, 350–400 W. — [NVIDIA H100 product page](https://www.nvidia.com/en-us/data-center/h100/)
- NVIDIA's architecture blog gives the dense / sparse pairs. For the H100 SXM5 (preliminary figures): BF16 1000 / 2000 TFLOPS, FP8 2000 / 4000, INT8 2000 / 4000 TOPS, FP32 (non-tensor) 60 TFLOPS. The sparse figure is "Effective ... using the Sparsity feature", which is 2x the dense figure. The same table gives A100 BF16 at 312 / 624 TFLOPS and 1555 GB/s. — [NVIDIA Technical Blog, "NVIDIA Hopper Architecture In-Depth"](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- So the dense BF16 figure for the final H100 SXM is 1,979 / 2 ≈ **989 TFLOPS**. This is derived from [NVIDIA H100 page](https://www.nvidia.com/en-us/data-center/h100/) together with the 2x sparsity convention in [NVIDIA Hopper blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/).
- G99 GPU: about 128 GFLOPS FP32 and about 17 GB/s (or 34.1 GB/s) memory bandwidth **[secondary, see Q1]** — [FSL Specs](https://fsl-specs.com/mobile-processor/mediatek-helio-g99/); [CPU-Monkey](https://www.cpu-monkey.com/en/cpu-mediatek_helio_g99)

### Inferences
These are my own calculations. Ratios computed from the figures above should be stated as approximate:

| Metric | Helio G99 (Mali-G57 MC2 / LPDDR4X) | H100 SXM | Ratio | Orders of magnitude |
|---|---|---|---|---|
| FP32 (non-tensor) | ~0.128 TFLOPS [secondary] | 67 TFLOPS | ~520x | ~2.7 |
| Best ML format: H100 BF16 dense vs G99 FP32 | ~0.128 TFLOPS | ~989 TFLOPS | ~7,700x | ~3.9 |
| Same, if the Mali runs FP16 at 2x the FP32 rate [unverified assumption] | ~0.256 TFLOPS | ~989 TFLOPS | ~3,900x | ~3.6 |
| Memory bandwidth | ~17.1 GB/s (34.1 GB/s if 64-bit) | 3,350 GB/s | ~196x (~98x) | ~2.0–2.3 |
| Memory capacity | phone RAM, shared with Android and the camera (8 GB on many G99 phones [unverified]) | 80 GB HBM3, dedicated | ~10x | ~1 |
| Power budget | a few watts for a phone SoC [no source found] | up to 700 W | ~100x+ | ~2 |

- The project's own engines (FASHN photo try-on, FLUX.2 shoes, video try-on) run on one H100 and still take seconds per frame. Given that, a device with about 1/4,000–1/8,000 of the tensor compute and about 1/200 of the bandwidth cannot run the same diffusion-class models in real time. This links the project's own observation to the figures above. It is not a published measurement.

### Gaps
- NVIDIA's product page now shows only sparsity values for the tensor rows. The dense figure (about 989 TFLOPS BF16) comes from halving them. NVIDIA's own final dense number, which I recall as 989.4 TFLOPS in the H100 datasheet or whitepaper, was not fetched **[unverified]**. The Hopper blog values (1000 / 2000) are marked preliminary.
- No official Helio G99 power or TDP figure was found.

### Sources (IEEE-ready)
- [8] NVIDIA Corp., "NVIDIA H100 Tensor Core GPU," product page and specifications. [Online]. Available: https://www.nvidia.com/en-us/data-center/h100/ (accessed Dec. 7, 2026). Supports: BF16 1,979 TFLOPS with sparsity, FP32 67 TFLOPS, 80 GB, 3.35 TB/s, 700 W (SXM).
- [9] NVIDIA Corp., "NVIDIA Hopper Architecture In-Depth," NVIDIA Technical Blog, Mar. 2022. [Online]. Available: https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/. Author list not captured; I believe it is M. Andersch et al. **[unverified]**. Supports: dense/sparse pairs, so sparse = 2x dense; A100 vs H100 comparison.

## Q3. AI benchmarks across phone chips (mid-range vs flagship)

### Takeaway
In ETH Zurich's AI Benchmark ranking, the G99's siblings (Helio G100 and G200, with the same Mali-G57 MC2 GPU and no NPU) score about 205–215. The Snapdragon 8 Elite scores 14,459, Snapdragon 8 Gen 3 10,213, Dimensity 9400 5,618 and Apple A18 Pro 4,329. That puts the G99 class 20–70x behind current flagships overall, and up to about 160x behind on INT8 CNNs. The G99 itself is not listed.

### Cited Findings
- AI Benchmark processor ranking, by Ignatov / ETH Zurich. The page is undated, with a copyright line of 2018–2026. Columns: INT8 CNNs, INT8 Transformer, FP16 CNNs, FP16 Transformer, INT8/FP16 Parallel, AI Score. — [AI Benchmark ranking](https://ai-benchmark.com/ranking_processors.html)
  - **Helio G100** (accelerator listed: GPU Mali-G57 MC2): INT8 CNNs 30, FP16 CNNs 74, FP16 Transformer 24, **AI Score 205**.
  - **Helio G200** (GPU Mali-G57 MC2): AI Score 215. **Dimensity 6300** (GPU Mali-G57 MC2): 184.
  - **Snapdragon 8 Elite** (Hexagon HTP Gen 4): INT8 CNNs 4754, INT8 Transformer 4995, FP16 CNNs 2861, **AI Score 14,459**.
  - **Snapdragon 8 Gen 3** (HTP Gen 3): **10,213**. **Dimensity 9400** (NPU 890): **5,618**. **Apple A18 Pro** (16-core Neural Engine): **4,329**. **Apple A19 Pro**: 5,586.
  - Mid-range chips with an NPU: Snapdragon 7 Gen 1 scores 1,386, Snapdragon 7 Gen 4 2,382 and Snapdragon 6 Gen 3 672.
  - Older Helio chips: G95 (Mali-G76 MP4) 214, G85 90.
  - Helio G99, Helio G96 and Dimensity 9300 are **not** in the current table.
- AI Benchmark 2019 paper: across the two years studied, mobile AI accelerator performance had been nearly doubling with each SoC generation. The paper evaluates chips from Qualcomm, HiSilicon, Samsung, MediaTek and Unisoc. — [Ignatov et al., arXiv:1910.06663](https://arxiv.org/abs/1910.06663)

### Inferences
- Since the G100 has the same CPU, GPU and memory as the G99 (see [2] in Q1), its score of about 205 is a fair proxy for the G99. Ratios against it: Snapdragon 8 Elite ~70x, 8 Gen 3 ~50x, Dimensity 9400 ~27x, A18 Pro ~21x. On INT8 CNNs, 8 Elite vs G100 is 4754 / 30 ≈ 158x, and on FP16 CNNs 2861 / 74 ≈ 39x.
- The "AI Accelerator" column shows that every G99-class chip runs ML on the GPU, because there is no NPU path. Even mid-range chips that have an NPU, such as the Snapdragon 7 Gen 1 at about 6.8x the G100, outperform it clearly.

### Gaps
- No Geekbench AI score for the Helio G99 was found in this search. Only Geekbench 6 CPU scores of about 724–729 single-core and 1,979–2,047 multi-core appeared, from user submissions on nanoreview **[secondary; snippet only]**: https://nanoreview.net/en/benchmark-ranking/mediatek-helio-g99
- MLPerf Mobile results were not researched, due to the tool-call budget. Its published results generally cover flagship chips, and I believe it has no G99 entry **[unverified]**.
- The AI Benchmark ranking page carries no date or version. Cite it with an access date.
- Venue of the 2019 paper: the arXiv page does not name a venue. I recall it appeared in the ICCV 2019 Workshops (IEEE/CVF ICCVW 2019), possibly with DOI 10.1109/ICCVW.2019.00447 **[unverified; check on IEEE Xplore before citing]**.

### Sources (IEEE-ready)
- [10] A. Ignatov, "AI Benchmark: Ranking — Processors," ETH Zurich / AI-Benchmark.com. [Online]. Available: https://ai-benchmark.com/ranking_processors.html (accessed Dec. 7, 2026). Supports: AI scores of Helio G100 205, G200 215, SD 8 Elite 14,459, SD 8 Gen 3 10,213, Dimensity 9400 5,618, A18 Pro 4,329.
- [11] A. Ignatov, R. Timofte, A. Kulik, S. Yang, K. Wang, F. Baum, M. Wu, L. Xu, and L. Van Gool, "AI Benchmark: All About Deep Learning on Smartphones in 2019," arXiv:1910.06663, Oct. 2019. [Online]. Available: https://arxiv.org/abs/1910.06663. Supports: mobile AI accelerator performance nearly doubling with each generation; benchmark methodology across vendors.

## Q4. Thermal throttling of smartphones under sustained GPU / ML / camera load

### Takeaway
Measurement studies agree that phones cannot sustain peak clocks. On a phone (Nexus 6P), throttling cut median app frame rates by 10–34%, for example from 35 to 23 FPS. A Dimensity 9000 phone running continuous DNN inference with TFLite reached its throttling threshold in about 2.5 minutes, with CPU clocks falling from about 3 GHz to as low as 1 GHz. A Snapdragon 8 Gen 3 phone ran continuous on-device LLM inference and rose from about 34 °C to above 40 °C in about 500 s, settling near 42 °C. These figures match the project's own drop from 18–22 FPS to 10–13 FPS at about 41 °C.

### Cited Findings
- **Bhat, Gumussoy and Ogras (DATE 2019).** Tested a Nexus 6P (Snapdragon 810) on Android 7, comparing behaviour with and without thermal throttling. Median frame rate fell from 35 to 23 FPS in the Paper.io game (34%), from 35 to 28 FPS in the Amazon app (20%), from 42 to 38 FPS in Google Hangouts (10%) and from 35 to 24 FPS in a Facebook game (31%). Throttling made the GPU spend much less time at its two highest frequencies. The governors throttle the whole system rather than just the app causing the heat. The 3DMark GT1 test on an Odroid-XU3 (Exynos 5422) fell from 97 to 86 FPS. — [Bhat et al., arXiv:1904.09814](https://arxiv.org/abs/1904.09814) (full text read). The study is from 2019, just before the preferred 2020–2026 window.
- **Gao et al. (2025).** Tested a Redmi K50 Pro (Dimensity 9000) in a continuous multi-DNN thermal stress test at 35 °C ambient. Time until throttling: **TFLite 2.5 min**, Band 9.7 min, and the authors' ADMS 13.9 min. Under TFLite, the CPU and GPU reached the 68 °C throttling threshold within 2–3 minutes. The CPU fell from about 3 GHz to as low as 1 GHz, and the GPU periodically dropped to about 500 MHz. The introduction reports up to **4.3x** performance degradation for existing frameworks under continuous workloads, without naming the setup. It also reports an average temperature rise of 18 °C during continuous operation. — [Gao et al., arXiv:2503.21109](https://arxiv.org/html/2503.21109v1) (HTML read)
- **Xiao, Huang, Chen and Tian (2024, rev. 2026).** Tested a Xiaomi 14 Pro (Snapdragon 8 Gen 3) over 20 consecutive LLM runs. Temperature started at about 34 °C, rose above 40 °C within about 500 s, and levelled near 42 °C after about 1000 s. Prime and performance CPU cores dropped clock rapidly in later rounds. A warm start above 35 °C lowered performance, and a cool start below 30 °C delayed throttling. When an LLM ran alongside YOLOv11n, battery temperature rose from 28 °C to 47 °C over five runs and caused severe prime-core throttling. Dimensity 9300 and Kirin 9000E tablets fluctuated by at most about 10%. Adreno GPU throughput stayed relatively stable. — [Xiao et al., arXiv:2410.03613](https://arxiv.org/html/2410.03613) (HTML read, sections V-C and V-D). Note: one search summary said frequency "nearly halved by the ninth round". The paper itself says the **99th** inference round, which the fetch flagged as inconsistent with 20 runs. **Do not cite the "halved" figure without checking the PDF.**
- **Bantock, Al-Hashimi and Merrett (IEEE Embedded Systems Letters, accepted Apr. 2020).** On a modern smartphone running real interactive workloads (the paper names 3D games, VR and AR as sustained workloads), frequency capping during thermal throttling increased frame-rate defects by **up to 146%**. Their proposed "task utilization scaling" cut defects by up to 18%, or alternatively lowered skin temperature by up to 2 °C. — [IEEE Xplore 9081929](https://ieeexplore.ieee.org/document/9081929/) **[snippet only]**; accepted manuscript at [Southampton ePrints 439709](https://eprints.soton.ac.uk/439709/). Bantock's PhD thesis reports up to 43% more dropped frames, and up to 8.5% fewer with the new method. This is a different metric. — [Southampton ePrints 448514](https://eprints.soton.ac.uk/448514/) **[snippet only]**
- Other relevant studies, seen only as search summaries **[snippet only; not verified]**:
  - The "Phoenix" thermal-aware multi-DNN inference study for mobile video apps notes that continuous multi-DNN inference throttles even with optimised allocation (ACM, DOI 10.1145/3793860): https://dl.acm.org/doi/full/10.1145/3793860
  - A study ran YOLOv8l-cls classification for 15 minutes on a Galaxy S21 Ultra, tracking CPU, GPU and 5G modem temperatures, and argues they must be managed jointly (ACM, DOI 10.1145/3662004.3663555): https://dl.acm.org/doi/pdf/10.1145/3662004.3663555
  - A 2020 paper on thermal throttling in long-term CNN inference on a CPU edge device: https://arxiv.org/abs/2010.06291
  - OODIn (2021) detects throttling within about 800 ms and switches processor: https://arxiv.org/abs/2106.04723

### Inferences
- The project's live overlay fell from 18–22 FPS to 10–13 FPS. Using midpoints (20 to 11.5), that is about a 40–45% drop. It sits at or a little beyond the top of the 10–34% range Bhat et al. measured for ordinary apps. That fits a heavier workload: camera, pose ML and rendering all at once.
- The project's trigger temperature of about 41 °C sits in the same range where Xiao et al. saw a Snapdragon 8 Gen 3 flagship plateau (about 40–42 °C) under sustained AI load. Even a flagship is thermally limited at this point, and a mid-range phone with less headroom cannot do better.
- Gao et al.'s 68 °C threshold is a chip (junction) temperature. The project's 41 °C is probably a battery or skin reading. Do not compare them directly.
- Throttling hits the whole system, CPU and GPU together (Bhat et al.; Gao et al.). A try-on pipeline that runs camera capture, segmentation or pose estimation, and rendering at the same time therefore loses throughput on every stage at once.

### Gaps
- I found no peer-reviewed study that measures sustained throttling on the Helio G99 itself, or on Mali-G57 phones specifically.
- I found no peer-reviewed study measuring sustained AR or camera-plus-ML frame rate on Android over time. The only AR-specific item was a non-peer-reviewed HackerNoon blog post on iPhone ARKit, which was not used.
- Bantock et al.: exact volume, issue, pages and DOI were not retrieved. I believe it was IEEE ESL, vol. 13, no. 1, 2021 **[unverified]**. Check the IEEE Xplore record (document 9081929).
- The DOI for Bhat et al. (DATE 2019) was not retrieved. Cite the arXiv version or look it up in IEEE Xplore.
- Gao et al. and Xiao et al. are arXiv preprints with no peer-reviewed venue stated.

### Sources (IEEE-ready)
- [12] G. Bhat, S. Gumussoy, and U. Y. Ogras, "Power and Thermal Analysis of Commercial Mobile Platforms: Experiments and Case Studies," in *Proc. Design, Automation & Test in Europe Conf. (DATE)*, Special Session, 2019; arXiv:1904.09814. [Online]. Available: https://arxiv.org/abs/1904.09814. Supports: throttling cut median FPS from 35 to 23 (34%) and by 10–31% in other apps on a Nexus 6P.
- [13] Y. Gao, Z. Zhang, P. K. Donta, C. K. Dehury, X. Wang, D. Niyato, and Q. Zhang, "Optimizing Multi-DNN Inference on Mobile Devices through Heterogeneous Processor Co-Execution," arXiv:2503.21109, Mar. 2025. [Online]. Available: https://arxiv.org/abs/2503.21109. Supports: TFLite throttled after 2.5 min on a Dimensity 9000 phone; CPU fell from about 3 GHz to about 1 GHz; up to 4.3x degradation.
- [14] J. Xiao, Q. Huang, X. Chen, and C. Tian, "Understanding Large Language Models in Your Pockets: Performance Study on COTS Mobile Devices," arXiv:2410.03613, Oct. 2024 (v5 Feb. 2026). [Online]. Available: https://arxiv.org/abs/2410.03613. Supports: Snapdragon 8 Gen 3 phone went from 34 °C to above 40 °C in about 500 s and plateaued near 42 °C; CPU throttling in later rounds; battery 28 °C to 47 °C when co-running YOLO.
- [15] J. R. B. Bantock, B. M. Al-Hashimi, and G. V. Merrett, "Mitigating Interactive Performance Degradation From Mobile Device Thermal Throttling," *IEEE Embedded Systems Letters*, accepted Apr. 2020. IEEE Xplore doc. 9081929. [Online]. Available: https://ieeexplore.ieee.org/document/9081929/. Supports: frequency capping raised frame-rate defects by up to 146% **[snippet only; volume and DOI unverified]**.

## Q5 (optional). Share of mid-range / low-end Android devices (Pakistan or global)

### Takeaway
In Pakistan, budget-focused brands lead the market. StatCounter for November 2026 has Infinix at 16.21%, almost level with Samsung at 16.35%, while Apple holds 9.58%. This suggests most users are on mid-range or budget Android phones, but vendor share is not the same as price-tier share.

### Cited Findings
- Pakistan mobile vendor market share, November 2026: Samsung 16.35%, **Infinix 16.21%**, Vivo 12.2%, Oppo 10.55%, Xiaomi 10.16%, Apple 9.58%. Tecno and Realme were not shown in the retrieved view. StatCounter measures share of page views from its tracked sites, not devices sold. — [StatCounter Global Stats, Mobile Vendor Market Share Pakistan](https://gs.statcounter.com/vendor-market-share/mobile/pakistan)

### Inferences
- Infinix, the brand of the project's test phone, has about one-sixth of tracked mobile web traffic in Pakistan. Infinix's lineup is largely budget and mid-range. So a G99-class phone represents a common target user, not an edge case. This is an inference: StatCounter gives no breakdown by device price.

### Gaps
- I found no reliable source on mid-range vs flagship share by **price band** for Pakistan or globally. Candidates to check are Counterpoint Research or IDC price-band reports, often paywalled, and the PTA (Pakistan Telecommunication Authority) annual report on local assembly by brand.
- No figures for Helio G99 market penetration were found.

### Sources (IEEE-ready)
- [16] StatCounter, "Mobile Vendor Market Share Pakistan," StatCounter Global Stats, Nov. 2026. [Online]. Available: https://gs.statcounter.com/vendor-market-share/mobile/pakistan (accessed Dec. 7, 2026). Supports: Infinix 16.21% vs Samsung 16.35% vs Apple 9.58% share of mobile web traffic in Pakistan.
