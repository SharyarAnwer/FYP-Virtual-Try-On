# Dress one frame, then let VACE carry it

No open-weights model has yet been shown to put a new top, trousers and shoes on a person in a phone video, so the best answer for this project is a pipeline rather than a single model. **FLUX.2 [dev] dresses one frame of the video with the whole outfit (plus a back-facing frame if the person turns). Wan2.1-VACE-14B then spreads that look across the other frames, but it may only repaint a mask that covers the clothes and feet. Finally, the original pixels are pasted back everywhere else.** This design follows directly from your JoyAI-Video-Edit test. JoyAI was fast and steady, but it has no mask, so nothing stopped it from turning the trousers into shorts. VACE is the only well-documented open model that takes a per-pixel mask, the original video and several reference pictures in one run, and it is Apache-2.0 licensed. The runner-up is **OmniTryOn**, the only released video try-on model that lists shoes and the top scorer on a multi-item benchmark. Three things hold it back: it has no licence, its code repository has only five commits, and it is unclear whether it can take several items in one pass. The estimated cost is **about $0.60–0.90 per 10-second video** on Modal H100s at 480×832 and 81 frames. That drops to about $0.35–0.45 in the best case and rises to about $2 at full quality. Today's MagicTryOn-1.3B engine costs **about $0.50 per video, measured**. The main risks are these: no open video model has been shown to keep a shoe's design on moving feet, every model has to invent the back of the outfit when the person turns, and VACE copies fine prints poorly unless a dressed frame anchors it. A five-step test costing roughly $3–4 of credit (about $5 with retries) will settle the choice before any app code changes.

## No released model has proven a full outfit on video yet

It helps to split the field into two families. **Dedicated video try-on models** (MagicTryOn, OmniTryOn, Eevee, CatV2TON, ViViD) were trained on shop-style clips of models wearing catalogue clothes. They hide the old garment with an "agnostic mask", a black-and-white video marking the area to redraw, and then redraw that area from a product photo. Most handle **one garment region per run**. MagicTryOn, your current engine, has separate scripts for the upper and lower body and never mentions shoes ([MagicTryOn GitHub](https://github.com/vivoCameraResearch/Magic-TryOn)). **General video editors** (Wan VACE, Wan-Animate, Bernini-R, JoyAI-Video-Edit) were not built for clothes. They change an existing video according to text and reference pictures, and only some of them accept a mask.

The papers that come closest to the goal have not released anything usable. DreamVVT (ByteDance) advertises complete outfits "including tops, bottoms, skirts, shoes, socks" and 360-degree turns ([DreamVVT project](https://virtu-lab.github.io/)), but its GitHub repository holds only a README and figures ([DreamVVT GitHub](https://github.com/Virtu-Lab/DreamVVT)). TripVVT, InstructVVT, Dress&Dance and Vanast are paper-only or have no confirmed weights, and so are the first-frame propagation models OIE and FFP-300K. Among the models you can actually download, **OmniTryOn is the only video model that lists shoes**, alongside tops, bottoms and handbags ([OmniTryOn arXiv](https://arxiv.org/html/2606.08514)). Even OmniTryOn reports no shoe-specific results; shoes appear only in its supplementary pictures. No footwear video benchmark exists at all, so **nobody has measured how well any open model keeps a shoe's design on moving feet**.

Turning around is the second blind spot. The standard benchmark, ViViD-S, removes back-facing frames because the product photo only shows the front ([CatV2TON arXiv](https://arxiv.org/html/2501.11325v1)). Published scores therefore say almost nothing about the moment your user shows their back. DreamVVT found that **two dressed keyframes beat one in turnaround scenes** ([DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)). That is the most useful hint for this project, because your photo engine already dresses back views from back product pictures.

The released dedicated models are also weak on real-world footage. In DreamVVT's human study on in-the-wild videos, MagicTryOn scored **1.19 out of 5 for keeping the garment's look and 1.88 for smoothness over time** ([DreamVVT arXiv](https://arxiv.org/html/2508.02807v1)). On TripVVT's in-the-wild benchmark, a Gemini judge rated **43% of MagicTryOn results as successful, against 91% for the unreleased TripVVT** ([TripVVT arXiv](https://arxiv.org/html/2604.27958v1)). The best result for you will therefore come from combining two things. The first is the open model that already works well for you: FLUX.2 [dev] on still images. The second is a video model that is good at carrying a look through motion while leaving everything else alone.

## A mask, not a bigger model, stops the legs being repainted

Your JoyAI result was not bad luck. JoyAI-Video-Edit takes an instruction, a video and reference pictures but **no mask** ([JoyAI README](https://raw.githubusercontent.com/jd-opensource/JoyAI-Video-Edit/main/README.md)), so the model itself decides which pixels to change. Editors of this kind often spill edits onto the wrong places. Lucy-Edit changed the clothes of all three people in a clip when asked to edit one ([OpenVE-3M](https://arxiv.org/html/2512.07826v3)). The closed Kling O3 "tends to regenerate the video rather than make a localized clothing edit" ([InstructVVT](https://arxiv.org/html/2608.14070)).

The numbers show how big the gap is. On TripVVT-Bench, the background error (BG-L1, lower is better) is **0.0515 for mask-based MagicTryOn, against 0.2040 for Kling O3 and 0.2659 for UniVideo** ([InstructVVT](https://arxiv.org/html/2608.14070)). TripVVT's own experiments point the same way. Its video error score (VFID-I, lower is better) is 20.72 with everything switched on. It rose to 33.25 without the human mask and to 33.66 without the pose skeleton ([TripVVT arXiv](https://arxiv.org/html/2604.27958v1)).

The mask also explains why your paste-back trick failed with JoyAI. Pasting the original pixels back outside the shoes only works if the model leaves the body where it was. JoyAI moved the feet, so the paste-back produced floating shoes with the old slides showing (your full-frame test of 2 December). A masked model treats the unmasked pixels as fixed. The redrawn clothes stay attached to the real body, and the paste-back lines up.

VACE is built around exactly this idea. You give it three inputs:

| VACE input | What it is |
|---|---|
| Source video | The original clip |
| Mask video | White means "redraw", black means "keep" |
| Reference pictures | One or more pictures of the items to put in |

([VACE GitHub](https://github.com/ali-vilab/VACE)). Inside the model, each frame is split into the part to change and the part to keep, and the two are processed separately. The reference pictures are added as extra frames at the start of the clip and removed again at the end. The model was trained with several references at once ([VACE paper](https://arxiv.org/html/2503.07598)). In ComfyUI you can also place several items side by side on one reference picture ([ComfyUI VACE docs](https://docs.comfy.org/tutorials/video/wan/vace)). The same docs describe a mode that fixes the first and last frames of a clip, and that is how a FLUX.2-dressed frame can be handed to VACE. The mask is not perfect on its own. Every frame passes through the model's image compressor (its VAE), and practitioners report "masking degradation" ([Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)). Their workflows blur the mask edge and composite the original pixels back ([oxen.ai VACE guide](https://ghost.oxen.ai/how-to-use-wan-2-1-vace-to-generate-hollywood-level-video-edits/)). That is why paste-back is a fixed step of the recommended pipeline, not an optional extra.

VACE's known weakness is copying fine detail from a reference picture. The DreamSwapV benchmark includes 1,045 garment swaps. On it, VACE scored **39.66% on matching the reference's appearance, against 45.22% for the best method, and 2.09 against 3.35 for user-rated detail**. In one coat-to-coat example "all baselines fail to keep the reference appearance" ([DreamSwapV](https://arxiv.org/html/2508.14465v1)). The Eevee authors saw plain VACE "paste the garment onto the target area" and sometimes produce solid white clothing ([Eevee arXiv](https://arxiv.org/html/2511.18957v2)). RunPod found a trade-off: a strong setting keeps the person's likeness but refuses to change a dress's colour ([RunPod](https://www.runpod.io/blog/the-dos-and-donts-of-vace)).

This is why the recommended pipeline does not ask VACE to draw the logo, stripes and shoe design from scratch. FLUX.2 draws them once in a still frame, where your own tests show it working, and VACE only has to keep that look steady as the person moves. To be fair to the alternatives, VACE is not the best propagator on paper. On a general first-frame editing benchmark it scored 6.07, against about 7.6 for the FFP-300K model ([FFP-300K arXiv](https://arxiv.org/html/2601.01720v2)). But FFP-300K, like OIE, has no confirmed public weights. VACE is the best masked propagator you can download, not the best one ever published.

## Eight candidates compared side by side

The two tables below use three labels. **"Yours"** means measured in this project's own Modal runs (your engine notes, November–December 2026). **"Pub."** means measured by someone else and published. **"Est."** means a number calculated by scaling other measurements; no one has timed it. The first table covers quality and the second covers practical limits.

| Candidate | Shoes | Logos, stripes, colours | Turning and back view | Keeps face, background, other clothes |
|---|---|---|---|---|
| **FLUX.2 keyframe → Wan2.1-VACE-14B (masked) → paste-back** | Right in stills (yours); on moving feet untested | Detail comes from the FLUX.2 frame; VACE alone is weak on fine detail (pub.) | A FLUX.2 back keyframe can be added; untested | Strong by design: mask plus paste-back |
| **OmniTryOn (14B)** | Listed; no shoe scores | Best multi-item scores (pub.); some leftover artifacts from its training data | Claims a 96-frame fast rotation; back view not discussed | Not measured |
| Wan2.2-Animate-14B, masked redraw (TripVVT recipe) | Not shown by anyone | Its relighting add-on shifts colours on purpose | Drifts when the person turns away (one guide) | Background kept; replace mode redraws the whole person |
| MagicTryOn-1.3B (current) / 14B / Turbo | No | Weak in the wild, 1.19/5 (pub.); Turbo worse | 1.88/5 (pub.); back view not addressed | Best background of the released models (pub.) |
| JoyAI-Video-Edit 1.1 | Right shoe only with a FLUX.2 frame; design simplified (yours) | Trousers recoloured (yours) | Steady through a turn (yours) | Poor: trousers to shorts, grey box, halo (yours) |
| Bernini-R (rv2v mode) | Not shown | Has a garment-swap example; not measured | Unknown | No mask, so edits can leak |
| HunyuanCustom (editing mode) | Not shown | One reference picture per run | Unknown | Has a mask video |
| Eevee (add-on for VACE-14B) | No | Better patterns in close-ups (pub.) | Unknown | Mask-based |

| Candidate | Resolution and length | Peak memory (VRAM) | H100 time per 10 s video | Licence | Code and weights |
|---|---|---|---|---|---|
| FLUX.2 + VACE-14B | 81 frames per run; 480p fits, 720p needs FP8 | FLUX.2 68 GB (yours); Wan 14B 71 GB at 480p and 81 GB at 720p, about 35–43 GB in FP8 (pub.) | About 6–12 min end to end (est.) | FLUX.2 [dev] non-commercial; VACE Apache-2.0 | Mature: official repo, ComfyUI, LightX2V |
| OmniTryOn | Trained on 49-frame clips | Not stated | 186 s per benchmark clip, GPU not stated (pub.) | None stated | Checkpoint on Hugging Face; 5-commit repo |
| Wan2.2-Animate-14B | 77-frame segments at about 1280×720 | Not published | About 10–12 min at 480p (est.) | Apache-2.0 | Official repo and ComfyUI |
| MagicTryOn-1.3B | 81 frames at 624×832 (yours) | 14B: 51.5 GB; Turbo: 21.3 GB (pub.) | About 8–9 min from a cold start, about $0.50 (yours) | CC BY-NC-SA 4.0 | Yes |
| JoyAI 1.1 | 720p, streaming length | Fits a 32 GB RTX 5090 at 480p (pub.) | About 12 s plus 96 s loading (yours) | Apache-2.0 | Yes |
| Bernini-R | 480p default; 121-frame 720p example | Not stated | Not stated | Apache-2.0 | Yes (diffusers and ComfyUI) |
| HunyuanCustom | 720×1280, 129 frames | 80 GB at 720p, 60 GB at 512p (pub.) | About 65 min per pass (est.) | Not checked | Yes |
| Eevee | 1088×816, 49 frames | Same as VACE-14B | Not stated | None stated | Add-on (LoRA) on Hugging Face |

**OmniTryOn is the strongest single-model rival.** On TryAny-Bench, its authors' own multi-item benchmark, it led on every reported measure:

| Measure | OmniTryOn | VACE | MagicTryOn |
|---|---|---|---|
| VFID-I (lower is better) | 14.70 | 17.98 | 18.26 |
| Gemini-judged quality | 9.23 | 8.03 | 7.85 |
| Time per clip | 186 s | 217 s | 356 s |

Human raters preferred OmniTryOn in 70.5–93.3% of pairwise comparisons ([OmniTryOn arXiv](https://arxiv.org/html/2606.08514)). The caveats are real, though. On a ViViD subset, MagicTryOn beat it on VFID-I (9.49 against 10.64). It was trained on only 1,243 shop videos, built partly with MagicTryOn as a teacher, and its leftover artifacts had to be filtered by hand. The paper gives its input as "a wearable object image", so it is unclear whether a top, trousers and shoes can go in together. The repository has about 13 stars, five commits, a placeholder where the setup steps should be, and no licence ([OmniTryOn GitHub](https://github.com/xcltql666/OminTryOn)). With no licence, all rights stay with the authors, so you would need to email them before relying on it in your report. OmniTryOn also cannot reuse the FLUX.2 dresser you have already tuned for colour, hems and tucking.

**Wan2.2-Animate is the closest thing to a proven recipe, but with drawbacks.** TripVVT built 10,031 training clips this way. It dressed the first frame with Nano Banana, then spread the look with Wan-Animate, guided by pose skeletons and garment masks ([TripVVT arXiv](https://arxiv.org/html/2604.27958v1)). However, the paper does not say how many clips it threw away, and it left shoes out. TripVVT's own model sometimes changed boots and a skirt that should have stayed the same. Wan-Animate's replace mode redraws the whole masked person. Its relighting add-on deliberately changes the subject's colours to match the scene's lighting ([Wan-Animate paper](https://arxiv.org/html/2509.14055v1)). A third-party guide reports drift when the person turns away ([wan-animate.com guide](https://wan-animate.com/posts/wan-2-2-animate-motion-types-style-consistency-guide)), and community testers call it "generally too strong" ([Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)). The newer Wan-Animate-2 does not mention a replace mode at all ([Wan-Animate-2 card](https://huggingface.co/Wan-AI/Wan-Animate-2-14B)). Use it as the fallback if VACE fails, not as the first choice.

**MagicTryOn stays as the safety net for top and trousers only.** Its maintainers confirmed "missing legs for shorts and split-leg artifacts for dresses", which they blame on the mask conditioning ([Issue #23](https://github.com/vivoCameraResearch/Magic-TryOn/issues/23)). Later papers report that it often fails to keep patterns ([Eevee arXiv](https://arxiv.org/html/2511.18957v2)) and sometimes does not replace the garment at all ([InstructVVT](https://arxiv.org/html/2608.14070)). The Turbo version took 6.69 s instead of 345 s on an H20 GPU, but it scored worse on every measure, for example SSIM 0.8745 against 0.9011 ([MagicTryOn paper v3](https://arxiv.org/html/2505.21325v3)). Adding a separate shoe pass after MagicTryOn's two passes would mean three redraws of the same body, and errors would build up with each one.

**Editors without a mask cannot protect the trousers.** Bernini-R (ByteDance, Apache-2.0, released June 2026) has an example that swaps a garment from a reference picture, but it takes no mask ([Bernini-R card](https://huggingface.co/ByteDance/Bernini-R)). In JD's own study, human raters slightly preferred JoyAI over it, 48% to 44% ([JoyAI paper](https://arxiv.org/abs/2608.03974)). Kiwi-Edit has no mask either, and Lucy-Edit takes no reference picture at all. HunyuanCustom does take a mask video, but only one reference picture per run, and it peaks at 80 GB at 720p ([HunyuanCustom GitHub](https://github.com/Tencent-Hunyuan/HunyuanCustom)). That means three slow passes for one outfit.

Two upgrade options remain if plain VACE disappoints on detail. Eevee is an add-on (a LoRA) for VACE-14B. In close-ups it beat MagicTryOn on garment detail (VFID-R 0.274 against 0.607). On full-body shots, however, MagicTryOn still scored better, and Eevee does not do shoes ([Eevee arXiv](https://arxiv.org/html/2511.18957v2)). Wan2.2-VACE-Fun-A14B was rated "better in every way" by one community tester ([Banodoco Wan KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)). But its README does not document masks or multiple references ([VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun)), and Wan2.2's A14B models need at least 80 GB on a single GPU even with offloading ([Wan2.2 README](https://github.com/Wan-Video/Wan2.2)).

## A 10-second video costs about 35 cents to 2 dollars

Modal charges **$4.29 per hour for an H100, which is $0.0715 per minute** ([Modal pricing](https://modal.com/pricing)). Wan-family models work best on 81-frame clips ([RunPod](https://www.runpod.io/blog/the-dos-and-donts-of-vace)) and were trained at 16 frames per second ([VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun)). A 10-second video can therefore be processed in one of two ways:

| Option | Frames | Runs needed | Cost of the costliest step |
|---|---|---|---|
| A | 81 frames at about 8 fps (what your current engine already does) | One run | About half of option B |
| B | 161 frames at 16 fps | Two overlapping runs | About twice option A |

Your users move slowly, so option A is the sensible default. It halves the most expensive step. 480×832 is also very close to a phone's 9:16 portrait shape, and both sides divide by 16 as VACE requires ([ComfyUI VACE docs](https://docs.comfy.org/tutorials/video/wan/vace)).

No one has published H100 timings for VACE. The VACE rows below are scaled from the closest measured model, Wan2.1-I2V-14B, which belongs to the same 14-billion-parameter Wan2.1 family as VACE-14B. That model takes **366 s per 81-frame 480p clip at 40 steps on an H200 (71 GB peak), and 974 s at 720p (81 GB peak)** ([LightX2V benchmark](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/getting_started/benchmark_source.md)). An H200 has about the same computing power as an H100, and VACE adds extra layers, hence the 370–460 s estimate per run.

| Step of the recommended pipeline | Time on one H100 | Cost | Basis |
|---|---|---|---|
| FLUX.2 [dev] front keyframe (top, trousers and shoes) | About 76 s | About $0.09 | Yours |
| FLUX.2 back keyframe, only if the person turns | About 76 s | About $0.09 | Yours |
| Masks (human parsing or SAM2) and pose skeleton | About 1 min | About $0.07 | Est. |
| VACE-14B, 81 frames, 480×832, 40 steps, no speed-ups | About 6–7.5 min | About $0.44–0.55 | Est. |
| The same with quality-safe speed-ups | About 2.7–3.8 min | About $0.19–0.27 | Est. |
| Paste-back and colour matching | Seconds, on CPU | About $0 | Yours (`Framer.keep`) |
| Cold starts (FLUX.2 load plus VACE load) | About 65 s (yours) plus 1–4 min (est.) | About $0.15–0.37 | Mixed |

Adding these up gives four scenarios. All are estimates, and Modal's CPU and memory charges add roughly 16% on top of each.

| Scenario | Total per 10 s video |
|---|---|
| Best case: warm machines, front keyframe only, safe speed-ups | **$0.35–0.43** |
| Typical: back keyframe and cold starts, safe speed-ups | **$0.59–0.89** |
| Typical, without speed-ups | $0.84–1.17 |
| Full quality: 161 frames at 624×832, no speed-ups | About $1.65–2.15 |

For comparison:

| Alternative | Cost per 10 s video | Basis |
|---|---|---|
| Today's MagicTryOn-1.3B engine | About $0.50 | Yours |
| JoyAI | About $0.13 including loading | Yours |
| OmniTryOn | About $0.25–0.45 per pass | Est., low confidence: the paper names neither the GPU nor the clip length |
| Wan-Animate at 480p | About $0.70–0.85 | Est. |
| HunyuanCustom | About $4.60 per pass | Est. |

Modal's Starter plan includes **$30 of credit per month** ([Modal pricing](https://modal.com/pricing)). That covers roughly **35–50 typical videos a month** with the recommended pipeline.

**Speed-ups fall into safe and risky groups.** Faster attention code (FlashAttention-3), TF32 maths, torch.compile and a conservative MagCache setting together made Wan2.2 2.28 times faster "without any quality degradation" ([Morphic via DEV](https://dev.to/muhammad_aliafridi_35ece/boosting-wan22-i2v-inference-on-8-h100s-25-faster-with-sequence-parallelism-magcache-4pfn)). MagCache already supports VACE ([MagCache](https://github.com/Zehong-Ma/MagCache)). LightX2V supports Wan2.1-VACE-14B, and its FP8 mode cut memory from 71 to 35 GB while running 1.92 times faster ([LightX2V benchmark](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/getting_started/benchmark_source.md)). FP8 is also what makes 720p fit on one 80 GB H100.

The risky trick is step distillation: a sped-up version of the model that takes 4 steps instead of 40. It is 26 times faster (14 s per 480p clip). However, users complain that distilled Wan models produce slow-motion movement ([LightX2V slow-mo fix](https://huggingface.co/rzgar/Wan2.2_I2V_LightX2V_Slow-Mo_Fix)), and MagicTryOn-Turbo lost on every quality measure. No source has tested any speed-up specifically on garment detail or colour. Keep distillation out until the quality is proven.

**More machines buy waiting time, not savings.** Wan 14B models can split one clip across several GPUs ([Wan2.1 README](https://github.com/Wan-Video/Wan2.1)). On the closest published scaling curve, 2 GPUs ran 2.04 times faster and 4 GPUs 3.70 times faster ([HunyuanVideo README](https://github.com/Tencent-Hunyuan/HunyuanVideo)). Four H100s would therefore cut the VACE step to about a minute for roughly 8% more money (est.), and the keyframes can run in parallel on your existing FLUX.2 H100s. On one H100, a typical end-to-end time of 6–12 minutes (est.) is similar to today's 8–9 minutes. Idle time also costs money: a container that waits 60 s after a job costs about $0.07 ([Modal cold-start guide](https://modal.com/docs/guide/cold-start)).

## Recommendation: FLUX.2 keyframes, masked VACE-14B, OmniTryOn as runner-up

**Best pipeline for top, trousers and shoes.** The pipeline has five steps.

| Step | What happens |
|---|---|
| 1. Sample | Take 81 frames from the phone video (about 8 fps) at 480×832. Make a per-frame mask covering everything from the neck to the soles, leaving out the face and hands. Your engine's human parsing or SAM2 can make it. |
| 2. Dress keyframes | Dress the clearest front frame with FLUX.2 [dev] all-in-one, using the same descriptions, colour matching and trouser rules as Photo try-on. If the person turns, also dress the most back-facing frame using the back product pictures. |
| 3. Propagate | Run Wan2.1-VACE-14B. Inputs: the source video, the mask, and the product cut-outs as reference pictures. The dressed frames are held fixed at their places in the clip. |
| 4. Paste back | Paste the original pixels back outside a slightly feathered mask, with the tone-matching you already use in `Framer.keep`. |
| 5. Optional smoothing | Interpolate the frames to a smoother playback rate. |

The FLUX.2 part is proven on stills in your own tests. VACE is the open model with the best-documented mask and multi-reference support. Putting a fixed keyframe into VACE this way is the part that is new and untested.

**Runner-up: OmniTryOn.** It is the only released video model that lists shoes and has beaten both VACE and MagicTryOn on a multi-item benchmark. If it accepts the whole outfit in one pass, it would be the simplest and possibly cheapest engine. It comes second because of its unclear licence, thin code, small training set and lack of any measurement of how well it keeps faces and backgrounds. Wan2.2-Animate's masked redraw (the TripVVT recipe) is the third choice. MagicTryOn-1.3B remains the fallback for top and trousers without shoes. Worth remembering when you explain this to your supervisor: your proposal only promised shoes on the live camera, so shoes in video are a bonus.

| Risk | Why it is expected | How the test reveals it | What to do |
|---|---|---|---|
| Shoe design lost on moving feet | No benchmark exists; VACE is weak on fine detail; the feet are small in a head-to-feet frame | Check shoe colour and design in walking frames | Run a second VACE pass on an enlarged feet crop; otherwise keep shoes photo-only |
| Back of the outfit invented or mismatched | Every first-frame method guesses the back; the benchmarks drop back views | The turning clip | Back keyframe from the FLUX.2 back view; two keyframes beat one in DreamVVT's tests |
| Prints simplified or "pasted on" | DreamSwapV and Eevee findings | Count the stripes and check the logo is readable | Keyframe anchor; then try Eevee or Wan2.2-VACE-Fun |
| Mask shape mismatch (new top longer than own top) | Your engine's white band at the waist; MagicTryOn issue #23 | Look at the waist and hems | Mask the whole body below the neck, not just the old garments |
| Grey box or halo at the mask edge | Your JoyAI test; reported VACE "masking degradation" | Look at the edges | Feathered paste-back plus tone matching |
| Speed-ups damaging detail | Distilled models move in slow motion; Turbo's quality drop | Compare with the run that used no speed-ups | Use safe speed-ups only |
| Memory at 720p | 81 GB peak in BF16 | Not needed | Stay at 480–624p, or use FP8 |

## A five-step test plan for about four dollars

Use two clips. The first is your own head-to-feet home video (the one JoyAI failed on). The second is a clip with a slow turn, such as the woman-turning demo. Pick one deliberately hard outfit: a striped or logo top, jeans, and the red-and-silver running shoe that JoyAI turned into a generic trainer. Cut both clips to 81 frames at about 8 fps, at 480×832.

Three downloads need your permission first, and the exact size of each should be checked on its download page before you agree:

| Download | Approximate size |
|---|---|
| Wan2.1-VACE-14B | About 32 GB for the main model file in ComfyUI's fp16 form ([ComfyUI VACE docs](https://docs.comfy.org/tutorials/video/wan/vace)), plus a text encoder and VAE |
| VACE-1.3B | About 7 GB |
| OmniTryOn checkpoint and its Wan2.1 base | Not stated |

All of them would go into Modal volumes like your other engines.

| Step | What runs | Est. cost | What to look for |
|---|---|---|---|
| 1. Inputs | FLUX.2 keyframes (front for both clips, back for the turning clip), masks and pose | About $0.50 | Keyframes pass the same blunt check as Photo try-on |
| 2. Plumbing | VACE-1.3B on clip 1 with keyframe, references, mask and paste-back | About $0.10–0.20 | Output lines up with the video and shows no grey box. Do not judge quality here. |
| 3. VACE-14B, A against B | Clip 1, 40 steps, no speed-ups. Run A uses product pictures only; run B adds the FLUX.2 keyframe. | About $1.00–1.30 | B should keep stripes and shoes clearly better; if so, keep the keyframe |
| 4. Turning | The better variant on the turning clip, with front and back keyframes | About $0.50–0.80 | The back matches the back product photo, with no sudden flips or flicker |
| 5. Runner-up | OmniTryOn on both clips (whole outfit in one pass if it accepts it, otherwise shoes alone) | About $0.60–1.00 | Side-by-side comparison with steps 3–4 |

Only after a pass is it worth spending about $0.20 more on a speed-up check. Repeat the winning run with FlashAttention-3 and a conservative MagCache setting, or with LightX2V FP8, and compare it to the run that used no speed-ups.

Judge every clip with the same blunt checks you use for photos:

| Check | Passes if |
|---|---|
| Trousers | Stay full length and the right colour |
| Shoes | Colour and main design visible in most frames where the feet show |
| Top | Stripes keep their count and direction; the logo stays readable |
| Face and background | Identical after paste-back, with no halo or box |
| Motion | No flicker at 8 fps |
| Back view | Believable when the person turns |

Log the time and peak memory of every run, so the estimates in this report become measurements.

The results then decide the next move:

| Result | Next move |
|---|---|
| Run B passes on both clips | It becomes the new video engine path |
| Clothes pass but shoes fail | Try one enlarged feet-crop pass. If that fails too, say plainly that open models cannot yet do shoes in video. |
| OmniTryOn is clearly better | Email its authors about the licence and switch |
| Both fail | Try Wan2.2-Animate or Wan2.2-VACE-Fun before falling back to MagicTryOn-1.3B for top and trousers |

## Conclusion

The research changes the question from "which model is smartest" to "which pixels is the model allowed to touch". Across the papers and your own tests, the line between usable and unusable video try-on is drawn by locality: a mask, a pose signal and a paste-back. Model size and speed matter less. JoyAI shows this most clearly, being fast, steady and still unusable. A useful side effect is that the photo engine becomes the quality source for the video engine. FLUX.2 already defines how the outfit looks, so every fix you make there carries over to video automatically: garment descriptions, colour matching, full-length trousers and tuck rules.

For the supervisor, the honest framing is that full-outfit video try-on with shoes is at the research frontier. The one paper that claims it, DreamVVT, has not released code. A careful four-dollar test that ends with "the shoes do not survive motion yet" would still be a defensible, evidence-backed result. Because 81 frames at 8 fps with safe speed-ups keeps the cost near today's 50 cents per video, the decision between VACE, OmniTryOn and the current engine can be made on visible quality alone.
