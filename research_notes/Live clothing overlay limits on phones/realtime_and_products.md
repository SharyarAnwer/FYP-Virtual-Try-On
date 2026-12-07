# Real-time and video virtual try-on: research speed limits, and what commercial live AR try-on actually covers

Research date: 7 Dec 2026. Each bullet gives IEEE-ready details inline (authors or organisation, title, venue or publisher, year, DOI or URL), then what it supports. "Derived" means I worked it out from the paper's own numbers. "Search snippet only" means I saw the fact in search results but could not open the page itself.

## Q1. How fast are the fastest "real-time" or "mobile" image try-on methods, on what hardware, and were any measured on phones?

### Takeaway
The best-known "mobile real-time" try-on network, DM-VTON, reaches about 40 to 43 FPS. That was measured on a datacenter Nvidia Tesla T4 GPU, at 256x192 resolution, on frontal, upper-body, plain-background images of women's tops. It was not measured on a phone. Diffusion try-on built for phones (Mobile Fitting Room on iPad in 2024, Mobile-VTON at CVPR 2026) makes one still image at a time and is not live video. The newest "real-time" diffusion try-on systems in 2026 only get there by making a few AI keyframes per second on a desktop GPU and warping them in between.

### Cited Findings
- **DM-VTON speed and hardware.** The abstract claims 40 FPS on a single Nvidia Tesla T4 GPU and 37 MB of memory. Section 4.2 says 43 FPS instead. The paper does not explain the mismatch. — K.-N. Nguyen-Ngoc, T.-T. Phan-Nguyen, K.-D. Le, T. V. Nguyen, M.-T. Tran, T.-N. Le, "DM-VTON: Distilled Mobile Real-time Virtual Try-On," IEEE ISMAR 2023 (poster paper), arXiv:2308.13798, 2023, doi:10.48550/arXiv.2308.13798 — [arXiv abstract](https://arxiv.org/abs/2308.13798); [full text (ar5iv)](https://ar5iv.labs.arxiv.org/html/2308.13798). I could not check the DOI of the IEEE proceedings (probably ISMAR-Adjunct), so cite the arXiv DOI.
- **DM-VTON Table 1, all timed on one Tesla T4.** Runtime per image: DM-VTON 23.27 ms (about 43 FPS derived), 69.82 GFLOPs, 37.79 MB. PF-AFN 35.80 ms (about 28 FPS), 293.25 MB. FS-VTON 37.49 ms (about 27 FPS), 309.25 MB. C-VTON 66.90 ms. SDAFN 83.42 ms. ACGPN 153.64 ms (about 6.5 FPS). DM-VTON's quality scores are slightly worse than its teacher's (FID 28.33 against FS-VTON 26.48; LPIPS 0.215 against 0.200). — [DM-VTON full text](https://ar5iv.labs.arxiv.org/html/2308.13798)
- **DM-VTON data and resolution.** It was trained and tested on VITON, which holds 16,253 frontal-view pairs of women and upper-body tops at 256x192. The paper does not say outright that timing was done at 256x192, but that is the dataset's resolution. — [DM-VTON (ar5iv)](https://ar5iv.labs.arxiv.org/html/2308.13798)
- **DM-VTON was never run on a phone.** The paper reports no phone or mobile-CPU measurement. "Mobile" refers to its MobileNetV2-based design, not to a test on a device. — [DM-VTON (ar5iv)](https://ar5iv.labs.arxiv.org/html/2308.13798)
- **DM-VTON's own stated limits:**
  - Its training data (VITON-Clean) has only simple backgrounds and good lighting.
  - In its 12-person pilot study, users reported inconsistent results for half-turn and crossed-arm poses.
  - The dataset is biased toward straight-arm frontal poses.
  - Source: [DM-VTON (ar5iv)](https://ar5iv.labs.arxiv.org/html/2308.13798)
- **DM-VTON code.** The official repo repeats the 40 FPS on T4 and 37 MB figures and names FS-VTON as the teacher network. Search snippet only. — KiseKloset, "DM-VTON," GitHub repository, 2023 — [GitHub](https://www.github.com/KiseKloset/DM-VTON)
- **On-device diffusion try-on on iPad.** Presented as the first on-device diffusion try-on system, built as an iPadOS app. It fine-tunes a diffusion model for garment control and compresses it to fit mobile storage and speed limits. It is labelled ongoing work. I found no latency figures in what I could see. — J. Blalock et al. (Georgia Tech), "Mobile Fitting Room: On-device Virtual Try-on via Diffusion Models," arXiv:2402.01877, 2024 — [arXiv](https://arxiv.org/abs/2402.01877?context=cs); [HTML](https://arxiv.org/html/2402.01877v1)
- **Phone diffusion try-on at CVPR 2026.** One user photo plus one garment photo gives one still image at 1024x768 (VITON-HD and DressCode). The abstract claims "commodity mobile devices" but names no phone or chip and gives no latency there. It contrasts itself with systems that rely on cloud GPUs. A search snippet from the paper says diffusion try-on models usually have memory use and latency beyond what mobile NPUs and GPUs can handle. — Z. Wan, C. Chen, R. Lin, J. Huang, T. Chen, Y. Xu, T. Liu, M. Gong, "Mobile-VTON: High-Fidelity On-Device Virtual Try-On," in Proc. IEEE/CVF CVPR, 2026, arXiv:2603.00947 — [arXiv](https://arxiv.org/abs/2603.00947)
- **"Real-time" diffusion try-on on a consumer GPU (Nov 2026).**
  - The screen updates at camera rate, 25 FPS at 720p. A new AI try-on frame is only made every 370 to 490 ms (about 2 to 2.7 per second, derived), on a single 16 GB consumer GPU whose model is not named in the abstract.
  - Every displayed frame is the latest AI keyframe, warped with optical flow.
  - The authors measure leftover flicker. The hem mask still fails on 3 to 4% of pairs.
  - It targets kurtas and sherwanis, and is checked on Western tops.
  - No phone measurement.
  - Source: J. J. Rout, S. K. Sabut, "LiveMirror: Real-Time Diffusion Virtual Try-On on a Consumer GPU and Its Self-Supervised Adaptation to Indian Ethnic Wear," arXiv:2611.30461, 2026 — [arXiv](https://arxiv.org/abs/2611.30461)
- **"Real-time" video try-on (Aug 2026).** The abstract only claims 26x lower latency and 11x higher throughput than models of similar size. It gives no FPS, resolution or hardware, and does not say which garment types. Not verified beyond the abstract. — Y. Cao, S. Feng, R. Duan, L. Wang, D. Shi, C. Yu, J. Xing, "LiveVVT: High-Fidelity Video Virtual Try-On in Real Time," arXiv:2608.26714, 2026 — [arXiv](https://arxiv.org/abs/2608.26714)

### Inferences
- In this literature, "real-time" means server-class GPU throughput at low resolution (256x192) on frontal, single-garment, upper-body images. It does not mean live video on a phone. In all of these sources I found no try-on network with a measured frame rate on an actual phone.
- The flow-based GAN family (PF-AFN, FS-VTON, DM-VTON) is the only group fast enough for per-frame use, about 27 to 43 FPS on a T4. It works frame by frame with no temporal model, and only for tops.
- Diffusion try-on, the current quality leader, still runs at a few keyframes per second even on a desktop GPU (LiveMirror). The live look comes from warping between keyframes. That matches a design of about one AI-dressed frame per second on a big GPU.

### Gaps
- I did not open the PF-AFN (Ge et al., CVPR 2021, "Parser-Free Virtual Try-on via Distilling Appearance Flows") or FS-VTON (He et al., CVPR 2022, "Style-Based Global Appearance Flow for Virtual Try-On") papers. Their speeds above come only from DM-VTON's Table 1, measured on a T4. Their author lists and DOIs need checking at CVF open access before citing.
- I could not get latency figures, or the exact device, for Mobile Fitting Room or Mobile-VTON. Check the full PDFs (results or efficiency sections).
- LiveMirror's GPU model and its flicker number, and LiveVVT's FPS and hardware, are not in the abstracts. Both are unrefereed arXiv preprints from late 2026.
- I searched for no other "MobileNet-based" real-time try-on papers beyond DM-VTON.

## Q2. How slow are video try-on methods (ViViD, CatV2TON, MagicTryOn, Tunnel Try-on, ClothFormer, FW-GAN, DreamVVT, SwiftTry), and do they handle flicker, shoes or whole outfits?

### Takeaway
Diffusion video try-on is an offline process. On one NVIDIA H20 (a datacenter GPU), a 64-frame clip at 624x832 takes about 204 s with ViViD, 209 s with CatV2TON and 345 s with MagicTryOn. Only MagicTryOn's distilled 4-step "Turbo" version gets to 6.69 s. Every recent paper names temporal flicker or jitter, and loss of garment detail, as the main open problems. None of the papers I checked claims shoe try-on. Multi-garment cases are described as still limited.

### Cited Findings
- **MagicTryOn runtime comparison.** All on a single NVIDIA H20, making a 64-frame video at 624x832 (Table 1):

  | Method | Time per clip | GPU memory | Derived per frame |
  |---|---|---|---|
  | ViViD | 204.183 s | 62.59 GB | about 3.2 s |
  | CatV2TON | 209.127 s | 27.66 GB | about 3.3 s |
  | MagicTryOn (20 steps) | 345.271 s | 51.51 GB | about 5.4 s |
  | MagicTryOn-Turbo (4 steps) | 6.69 s | 21.32 GB | about 9.6 frames/s, offline |

  The authors say Turbo is about 30x faster than CatV2TON. — G. Li, S. Zheng, H. Zhang, J. Chen, J. Luan, B. Ou, L. Zhao, B. Li, P.-T. Jiang, "MagicTryOn: Harnessing Diffusion Transformer for Garment-Preserving Video Virtual Try-on," arXiv:2505.21325v3, 2025 — [arXiv HTML](https://arxiv.org/html/2505.21325v3)
- **MagicTryOn on flicker and multi-garment cases.** It blames earlier methods' temporal jitter and appearance drift on weak spatio-temporal modelling. It says splitting spatial and temporal attention causes frame instability and garment flicker. It says earlier methods stay limited in multi-garment scenarios. It has no limitations section for its own method and does not list garment categories. It trains on VITON-HD, DressCode and ViViD data. — [MagicTryOn](https://arxiv.org/html/2505.21325v3)
- **ViViD.** Applying image try-on frame by frame gives temporally inconsistent results. Earlier video methods give low-quality, blurry output. The authors release what they call the largest and highest-resolution video try-on dataset. The abstract gives no runtime. — Z. Fang, W. Zhai, A. Su, H. Song, K. Zhu, M. Wang, Y. Chen, Z. Liu, Y. Cao, Z.-J. Zha, "ViViD: Video Virtual Try-on using Diffusion Models," arXiv:2405.11794, 2024 — [arXiv](https://arxiv.org/abs/2405.11794)
- **ViViD speed from a later paper.** A later paper lists ViViD at 2.07 s per denoising iteration, with the GPU not stated. Search snippet only. — "Once Is Enough: Lightweight DiT-Based Video Virtual Try-On via One-Time Garment Appearance Injection," arXiv:2510.07654, 2025 — [arXiv PDF](https://arxiv.org/pdf/2510.07654). Authors not checked.
- **CatV2TON.** Most existing methods struggle across image and video try-on, especially long videos. It uses overlapping-clip inference with Adaptive Clip Normalization to keep long videos temporally consistent while using less GPU memory. A search snippet says inference uses 15 DDPM steps with CFG 2.5, and training used 4 NVIDIA A100 GPUs. — Z. Chong, W. Zhang, S. Zhang, J. Zheng, X. Dong, H. Li, Y. Wu, D. Jiang, X. Liang, "CatV2TON: Taming Diffusion Transformers for Vision-Based Virtual Try-On with Temporal Concatenation," arXiv:2501.11325, 2025 — [arXiv](https://arxiv.org/abs/2501.11325)
- **Tunnel Try-on.** Video try-on had not been well solved before. The core difficulty is keeping clothing detail and coherent motion at the same time. The abstract gives no runtime, hardware or garment categories. — Z. Xu, M. Chen, Z. Wang, L. Xing, Z. Zhai, N. Sang, J. Lan, S. Xiao, C. Gao, "Tunnel Try-on: Excavating Spatial-temporal Tunnels for High-quality Virtual Try-on in Videos," arXiv:2404.17571, 2024 — [arXiv](https://arxiv.org/abs/2404.17571)
- **DreamVVT.** Earlier end-to-end methods depend on scarce paired data. They struggle to keep fine garment detail and temporal consistency in unconstrained, in-the-wild video. The abstract says nothing about multiple garments, shoes or runtime. — T. Zuo, Z. Huang, S. Ning, E. Lin, C. Liang, Z. Zheng, J. Jiang, Y. Zhang, M. Gao, X. Dong, "DreamVVT: Mastering Realistic Video Virtual Try-On in the Wild via a Stage-Wise Diffusion Transformer Framework," arXiv:2508.02807, 2025 — [arXiv](https://arxiv.org/abs/2508.02807). The full title is from memory and needs checking; the page confirms the authors and date.
- **SwiftTry.** Extending image try-on to video often causes frame-to-frame inconsistency. Overlapping frames between chunks is computationally costly. It claims better consistency and speed than its baselines but gives no figures in the abstract. It introduces the TikTokDress dataset. — H. Nguyen, Q. Q.-V. Nguyen, K. Nguyen, R. Nguyen, "SwiftTry: Fast and Consistent Video Virtual Try-On with Diffusion Models," arXiv:2412.10178, 2024 — [arXiv](https://arxiv.org/abs/2412.10178)
- **ClothFormer.** It has three modules: anti-occlusion warping, appearance-flow tracking, and a dual-stream transformer. It is described as the first transformer used for video try-on. — J. Jiang, T. Wang, H. Yan, J. Liu, "ClothFormer: Taming Video Virtual Try-on in All Module," in Proc. IEEE/CVF CVPR, 2022, pp. 10799–10808, doi:10.1109/CVPR52688.2022.01053 — [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2022/html/Jiang_ClothFormer_Taming_Video_Virtual_Try-On_in_All_Module_CVPR_2022_paper.html); [arXiv:2204.12151](https://arxiv.org/abs/2204.12151). The CVF page returned 403 to my fetch, so its flicker claims were not read directly.
- **FW-GAN.** An early GAN video try-on method. It warps past frames with optical flow (a flow-guided fusion module), refines textures with a warping net, and adds a parsing-constraint loss. — H. Dong, X. Liang, X. Shen, B. Wu, B.-C. Chen, J. Yin, "FW-GAN: Flow-Navigated Warping GAN for Video Virtual Try-On," in Proc. IEEE/CVF ICCV, 2019, pp. 1161–1170, doi:10.1109/ICCV.2019.00125 — [CVF Open Access](https://openaccess.thecvf.com/content_ICCV_2019/html/Dong_FW-GAN_Flow-Navigated_Warping_GAN_for_Video_Virtual_Try-On_ICCV_2019_paper.html)
- **Live keyframe-and-warp systems still flicker.** LiveMirror (Q1) measures leftover flicker and fails on 3 to 4% of hems even with keyframe warping. — [arXiv:2611.30461](https://arxiv.org/abs/2611.30461)

### Inferences
- The fastest high-quality diffusion video try-on I found (MagicTryOn-Turbo, 6.69 s per 64 frames on an H20) is still an offline batch job on a datacenter GPU. It uses the whole clip, both earlier and later frames, so it cannot run live. Full-quality models take about 3 to 5 s per frame.
- Temporal flicker or jitter is named as an unsolved problem in every video paper checked, from FW-GAN (2019) to MagicTryOn (2025) and LiveMirror (2026).
- None of the video try-on papers checked claims to do shoes. None shows a full top + bottom + shoes outfit in one pass. Multi-garment cases are described as still limited (MagicTryOn). This is a gap in the literature, not just a gap in my search.

### Gaps
- I could not confirm GPU and resolution for ViViD's and Tunnel Try-on's own runtime reports. The ViViD figure above comes from MagicTryOn's re-measurement on an H20.
- A TexTailor paper (arXiv:2609.39335) reportedly times ViViD and MagicTryOn on 4 A100 80 GB GPUs at 25 steps, but the numbers were cut off in the search snippet. Not verified.
- I did not open ClothFormer's or FW-GAN's results sections for runtime or resolution, so no figures are given for them.
- I did not open the DressCode dataset paper. Which categories MagicTryOn actually tested (upper, lower, dresses) is not confirmed.

## Q3. Which clothing categories do commercial try-on products support live, and which are generated?

### Takeaway
Commercial live (camera) AR try-on is well established for rigid or small items: glasses (Warby Parker, 2019), shoes (Wannaby/Gucci 2019, Amazon 2022, Snap), lipstick and makeup (ModiFace on Amazon 2019), and jewelry and watches (Perfect Corp). For real clothing, the large retailers use generative still images: on model photos (Google 2023, Walmart Choose My Model 2022) or on the shopper's uploaded photo (Google 2025, Walmart 2022, Perfect Corp 2025, ASOS). The one live clothing feature found, Snap's Garment Transfer, covers upper-body garments only. It does not support loose fits. It runs live only on mid-to-high-end phones and falls back to tap-to-capture on others.

### Cited Findings

**Snap (live AR, the only live clothing case found)**
- **Garment Transfer scope.**
  - It applies an upper-body garment from one reference image to a person in real time.
  - Supported items are shirts, sweatshirts, hoodies and coats. Loose-fitting garments are not supported.
  - Trousers and shoes are not covered; shoes have a separate Footwear Try-On guide.
  - Only one person per image. The docs say the component is not lightweight.
  - Source: Snap Inc., "Garment Transfer," Lens Studio documentation, accessed Dec 2026 — [docs.lensstudio.com](https://docs.lensstudio.com/develop/capabilities/ar/try-on/garment-transfer) (redirected from [developers.snap.com](https://developers.snap.com/lens-studio/features/try-on/garment-transfer))
- **Garment Transfer device tiers.**
  - Auto Run processes every frame for live video. With it off, the user taps to capture one frame, which is processed once; this mode is meant for lower-end devices.
  - Full-quality live works on mid-to-high-end iPhones. Fast live works mostly on high-end Androids. Other devices fall back to tap mode.
  - Source: [Lens Studio docs](https://docs.lensstudio.com/develop/capabilities/ar/try-on/garment-transfer)
- **Garment Transfer history.** Introduced in Lens Studio 4.34 (16 Nov 2022) for T-shirts, hoodies and jackets from one 2D image. Search snippet only. — Snap Inc., "Lens Studio 4.34," 2022 — [ar.snap.com](https://ar.snap.com/lens-studio-4.34?lang=en-US). A July 2024 update improved quality and stability and added neckline support for coats, blazers and hoodies. Search snippet only. — Snap Inc., "Lens Studio 5.0.17," 24 Jul 2024 — [ar.snap.com](https://ar.snap.com/blog/lens-studio-5.0.17)
- **Snap's 2026 overview of its try-on templates.**
  - Categories: clothing, footwear, eyewear, wrist accessories and makeup. Jewelry such as earrings is supported through face-mesh tracking.
  - Clothing uses a real-time 3D body mesh plus cloth simulation.
  - It names no lower-body garments and lists no clothing limitations.
  - Source: Snap Inc., "AR virtual try-on for ecommerce with Lens Studio," Snap AR blog, 27 Apr 2026 — [ar.snap.com](https://ar.snap.com/blog/ar-virtual-try-on-ecommerce-lens-studio)
- **Snap GenAI Suite garment generation.** It creates upper-body garments from a text prompt (hoodie, sweater, T-shirt, dress suit, bomber). Search snippet only. — [Snap docs](https://developers.snap.com/lens-studio/features/genai-suite/garment-generation)

**Google (generative still images, not live)**
- **2023 launch.** Shows clothes on real models with a diffusion model. Users pick a model who looks like them. Launched for women's tops in the US only, with men's tops planned later. No live camera. — L. Rincon (Google), "How AI makes virtual try-on more realistic," The Keyword (Google blog), 14 Jun 2023 — [blog.google](https://blog.google/products/shopping/virtual-try-on-google-generative-ai/); coverage: [TechCrunch, 14 Jun 2023](https://techcrunch.com/2023/06/14/googles-new-generative-ai-lets-you-preview-clothes-on-different-models)
- **2024 dresses.** Expanded to dresses with a new model, VTO-UDiT. Search snippet only. — Google, "Virtually try on dresses with our AI shopping tool," 2024 — [blog.google](https://blog.google/products/shopping/virtual-try-on-dresses/)
- **2025 own-photo try-on.**
  - Announced at I/O on 20 May 2025: the user uploads one full-length photo of themselves.
  - Launched in the US on 24 Jul 2025 and in Canada on 8 Oct 2025.
  - Search snippets only.
  - Source: Google, "Shop with AI Mode, use AI to buy and try clothes on yourself virtually," May 2025 — [blog.google](https://blog.google/products/shopping/google-shopping-ai-mode-virtual-try-on-update/); [Engadget](https://www.engadget.com/ai/googles-ai-mode-lets-you-virtually-try-clothes-on-by-uploading-a-single-photo-174820693.html); [Axios, 21 May 2025](https://www.axios.com/2025/05/21/google-ai-shopping-features-virtual-try-on-clothes)
- **Google Try-On help page, current.**
  - Input: an uploaded photo, or in the US a digital version made from a selfie. No live camera option is described.
  - Supported: tops, bottoms and dresses. Excluded: lingerie, swimwear and accessories.
  - Available in 18 countries, including the US, UK, India and Japan.
  - Google warns that images may contain errors in body shape or clothing detail, are only an approximation, do not show fit, and that baggy clothing can distort results.
  - Source: Google, "How the Google Try-On tool works," Google Shopping Help, accessed Dec 2026 — [support.google.com](https://support.google.com/googleshopping/answer/16253678?hl=en)
- **Shoes on Google.** Google regional blogs are titled about trying on "clothes and shoes." This suggests a later shoe expansion, but the help page I read does not list shoes. Not verified. — [Google AU blog](https://blog.google/intl/en-au/products/explore-get-answers/try-on-ai-shopping/)

**Amazon (live AR for shoes and makeup)**
- **Shoes, 2022.** Announced 9 Jun 2022 in the iOS Amazon Shopping app (US and Canada). The user points the phone camera at their feet and virtual shoes appear. Thousands of styles at launch, mostly sneakers (New Balance, Adidas, Reebok, Puma, Asics and others). — Amazon, "Amazon makes shopping easier with Virtual Try-On for shoes," About Amazon, 2022 — [aboutamazon.com](https://aboutamazon.com/news/retail/amazon-makes-shopping-easier-with-virtual-try-on-for-shoes); [TechCrunch, 9 Jun 2022](https://techcrunch.com/2022/06/09/amazon-gets-into-ar-shopping-with-launch-of-virtual-try-on-for-shoes)
- **Lipstick, 2019.** Live lipstick try-on (live video or selfie) from L'Oréal's ModiFace, rolled out in the US and Japan from mid-2019, running on AWS. Lipstick first. — L'Oréal, "L'Oréal's ModiFace brings AI-powered virtual makeup try-on to Amazon," 2019 — [loreal.com](https://www.loreal.com/en/articles/science-and-technology/l-oreal-modiface-brings-ai-powered-virtual-makeup-try-ons-to-amazon/); [Engadget, 4 Jun 2019](https://www.engadget.com/2019/06/04/amazons-live-mode-lets-you-try-on-makeup-via-its-app/)

**Walmart (generative stills on photos, not live)**
- **Choose My Model, 2022.** From the Zeekit acquisition (2021). Shows apparel on 50+ model photos of varied height, size and skin tone. — Walmart, "Walmart launches Zeekit virtual fitting room technology," 2 Mar 2022 — [corporate.walmart.com](https://corporate.walmart.com/news/2022/03/02/walmart-launches-zeekit-virtual-fitting-room-technology)
- **Be Your Own Model, 2022.** Shoppers use their own photo. Launched for over 270,000 women's apparel items on iOS, with Android to follow. — Walmart, "Walmart levels up virtual try-on for apparel with Be Your Own Model experience," 15 Sep 2022 — [corporate.walmart.com](https://corporate.walmart.com/news/2022/09/15/walmart-levels-up-virtual-try-on-for-apparel-with-be-your-own-model-experience); [TechCrunch, 14 Sep 2022](https://techcrunch.com/2022/09/14/walmart-introduces-virtual-try-on-tech-which-uses-customers-own-photos-to-model-the-clothing)

**Zalando (avatars and sizing, not live)**
- **Virtual fitting room.** A pilot in 2023 (reported as 25 markets), then a 3D avatar built from the customer's body measurements. Zalando self-reports up to 40% fewer returns in jeans in small pilots (with Levi's among the brands). That 40% figure is from a search summary. No live camera AR clothing found. — Zalando SE, "Zalando brings a virtual fitting room pilot to millions of customers," 2023 — [corporate.zalando.com](https://corporate.zalando.com/en/node/10419); Zalando SE, "Zalando enhances its virtual fitting room by enabling customers to create a 3D avatar with their body measurements" — [corporate.zalando.com](https://corporate.zalando.com/en/node/10672); [FashionUnited, Apr 2023](https://fashionunited.com/news/fashion/zalando-pilots-virtual-fitting-room-in-25-markets/2023042453470)

**ASOS (generative still on uploaded photo)**
- **Virtual try-on.** An ASOS help page describes a try-on tool that uses AI to make a preview of an item on a photo the shopper uploads. The fetch timed out, so this is a search snippet only. Date and categories not verified. — ASOS, "Can you tell me more about your new virtual try-on tool?," ASOS Customer Care, accessed Dec 2026 — [asos.com](https://www.asos.com/us/customer-care/engagement/can-you-tell-me-more-about-your-new-virtual-try-on-tool/)

**Gucci and Wannaby (live AR shoes)**
- **Gucci app, 2019.** Gucci's iOS app (June 2019) added live AR try-on for Ace sneakers, overlaying 19 models on the camera view of the user's feet. Built by Wannaby, which launched its Wanna Kicks app in Jan 2019. — VentureBeat, "Gucci's iOS app lets you try shoes on remotely in AR," 2019 — [venturebeat.com](https://venturebeat.com/business/guccis-ios-app-lets-you-try-shoes-on-remotely-in-ar); [Marketing Dive](https://www.marketingdive.com/news/gucci-adds-ar-sneaker-try-ons-to-its-mobile-app/557838/); [FashionUnited, Jul 2019](https://fashionunited.com/news/retail/gucci-introduces-ar-technology-for-its-ace-sneakers/2019070228700)
- **Gucci Snapchat shoe lenses.** Wannaby's foot tracking also powered Gucci's Snapchat AR shoe lenses. Search snippet only. — [Yahoo/WWD](https://news.yahoo.com/gucci-reveals-snapchat-ar-shoe-040122064.html)
- **Digital-only sneaker, 2021.** Gucci sold a digital-only sneaker (Virtual 25) for $11.99 in Gucci's app or $8.99 in Wanna's app. — [Dezeen, 19 Mar 2021](https://www.dezeen.com/2021/03/19/virtual-25-gucci-wanna-digital-sneaker/)

**Warby Parker (live AR glasses)**
- **Virtual Try-On, 2019.** Launched 4 Feb 2019 in the Glasses by Warby Parker app. Uses ARKit and the TrueDepth front camera to measure the face and place frames. Only on iPhone X, XS, XS Max and XR. Product Hunt lists 13 Mar 2019, which is probably a separate listing. — TechCrunch, "Warby Parker dips into AR with the launch of virtual try-on," 4 Feb 2019 — [techcrunch.com](https://techcrunch.com/2019/02/04/warby-parker-dips-into-ar-with-the-launch-of-virtual-try-on); [Engadget](https://www.engadget.com/2019/02/04/warby-parker-virtual-try-on-app/)

**Perfect Corp / YouCam (live AR for small items; generative for clothes)**
- **Live AR, small items.** Eyewear and earrings in 3D (2021). Jewelry and watch try-on made from one 2D product image (Oct 2023). Rings, bracelets and watches shown together in AR (2023). All are company press releases, self-reported. — Perfect Corp., "Perfect Corp. Expands from Beauty Tech to Fashion Tech with Hyper Realistic AI Virtual 3D Eyewear and 3D Earrings Try On," Business Wire, 3 Jun 2021 — [businesswire.com](https://www.businesswire.com/news/home/20210603005383/en); Perfect Corp., "Ultra Realistic Image to VTO Solution … for Jewelry and Watch Brands," Business Wire, 5 Oct 2023 — [businesswire.com](https://www.businesswire.com/news/home/20231005632497/en/Perfect-Corp.-Rolls-Out-Ultra-Realistic-Image-to-VTO-Solution-Turning-One-2D-Image-into-a-3D-Virtual-Try-On-for-Jewelry-and-Watch-Brands)
- **Generative clothes, 2025.** "GenAI Clothes" try-on launched May 2025 in the YouCam Makeup app, the online editor and an API. The press release page returned 403, so details come from search summaries. That it works on an uploaded photo rather than live camera is my inference from "GenAI", not verified. — Perfect Corp., "Available Now – Perfect Corp. Debuts New GenAI Clothes Virtual Try-On for Brand and Retailer Websites, Apps and API," Business Wire, 23 May 2025 — [businesswire.com](https://businesswire.com/news/home/20250523976398/en/Available-Now---Perfect-Corp.-Debuts-New-GenAI-Clothes-Virtual-Try-On-for-Brand-and-Retailer-Websites-Apps-and-API)
- **Generative fashion APIs, 2026.** Nine APIs (15 Jan 2026) for watches, bracelets, rings, earrings, necklaces, scarves, hats, shoes and bags, pitched as head-to-toe looks. Search snippet only. — Perfect Corp., "Perfect Corp. Unveils Range of New Modular APIs to Power Next Generation of Fashion Virtual Try On Experiences Powered by Generative AI," Business Wire, 15 Jan 2026 — [businesswire.com](https://www.businesswire.com/news/home/20260115898437/en/Perfect-Corp.-Unveils-Range-of-New-Modular-APIs-to-Power-Next-Generation-of-Fashion-Virtual-Try-On-Experiences-Powered-by-Generative-AI)

### Inferences
- The commercial split is consistent across vendors. Live camera AR is used for rigid or small, tracked items: glasses on the face, shoes on the feet, lipstick and makeup on the face, jewelry and watches on ears and wrists. Clothing is either generated as a still image (Google, Walmart, ASOS, Perfect Corp) or shown on an avatar (Zalando).
- Snap's Garment Transfer is the only live ML clothing product found. Even it covers upper-body, fitted garments only, for one person. Live quality is limited to higher-end phones, with a tap-to-capture fallback.
- No product found offers live, realistic trousers, dresses or full outfits on the user's own body. Google's photo-based tool does cover bottoms and dresses, but as a generated still, not live.

### Gaps
- **Amazon glasses.** I found no official Amazon announcement of eyewear try-on (searches returned only makeup). Not verified.
- **Amazon Snap tie-in.** I found no source that Amazon's shoe try-on uses Snap Camera Kit. Do not claim it.
- **Amazon apparel.** I did not check whether Amazon has launched a generative apparel try-on (2024 to 2026).
- **ASOS.** I did not research ASOS "See My Fit" (2020). The details of the current ASOS photo-upload tool are unverified because the fetch timed out.
- **Nike.** I did not research Nike (Nike Fit is foot measuring, not try-on). Not confirmed.
- **Zalando.** One trade report said Zalando planned to roll out try-on to all customers "this year". Year and format not verified.
- **Google shoes.** Not confirmed on the official help page.

## Q4. Are there market or industry reports saying live clothing AR is still unrealistic or limited?

### Takeaway
I found no authoritative analyst report (Gartner, McKinsey or similar) that directly says live clothing AR is unrealistic. The available support is vendor and company material, plus product docs and help pages. Snap's own docs restrict live garment transfer to fitted upper-body items. Google's own help page warns that its generated images are approximations with errors. Vendor blogs name fabric drape as the main obstacle.

### Cited Findings
- **Snap's own limits.** Upper-body only, no loose-fitting garments, one person, heavy runtime. Live only on mid-to-high-end phones, tap mode otherwise. — [Snap Lens Studio docs](https://docs.lensstudio.com/develop/capabilities/ar/try-on/garment-transfer)
- **Google's own warnings.** Generated images may get body shape or clothing details wrong, are an approximation, do not show fit, and baggy clothing can distort them. — [Google Shopping Help](https://support.google.com/googleshopping/answer/16253678?hl=en)
- **A vendor blog on fabric.** It names fabric simulation (drape, stretch, weight) as the main limit of virtual try-on, and says live AR depends on camera quality and lighting. Vendor content, low evidential weight. — Glance, "Virtual Try-On for Fashion Ecommerce," Glance AI blog, n.d. — [glance.com](https://glance.com/us/blogs/glanceai/ai-shopping/virtual-try-on-fashion-ecommerce)
- **An Alibaba article on drape.** Says try-on systems capture overall silhouette but struggle with fine drape in motion. It cites a 2024 study of six retail try-on platforms that I could not identify or verify. Low-quality source; do not cite the study claim. — Alibaba.com, "AI fashion try-on vs in-store fitting…," product insights article, n.d. — [alibaba.com](https://www.alibaba.com/product-insights/ai-fashion-try-on-vs-in-store-fitting-do-virtual-avatars-accurately-predict-drape-and-movement.html)

### Inferences
- The strongest citable evidence of the industry limit is the products' own scope and documentation. Snap restricts live garments to fitted tops. Every large retailer chose generated stills or avatars for clothing, while using live AR for glasses, shoes, makeup and jewelry. That is more defensible in a thesis than third-party market-report claims.
- Rigid items sit on well-tracked body parts (face mesh, feet, wrist), so placing a pre-made 3D model is enough. Clothing must deform with body shape, pose and fabric. This explanation is my inference; I found no primary source that makes the comparison directly.

### Gaps
- I found no peer-reviewed or analyst market report that directly compares live clothing AR with glasses, shoes or makeup AR. A follow-up could check eMarketer, "Retailers rely on virtual try-on to curb returns, boost conversions" ([emarketer.com](https://www.emarketer.com/content/retailers-rely-virtual-try-on-curb-returns-boost-conversions)), which I did not open, or Business of Fashion and Vogue Business coverage.
