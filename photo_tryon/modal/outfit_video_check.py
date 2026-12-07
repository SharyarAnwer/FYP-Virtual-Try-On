"""Checks outfit_video_engine.py on this computer, with no Modal call and no GPU: the key frame choice, the masks,
the putting back, the photo engine's steps for the key frames (with stand-ins for its deployed pieces), and the
whole job from the frames to the videos (with stand-ins for reading the video, FLUX.2 and VACE).

usage: python outfit_video_check.py          (prints each check; ends with "all checks passed")
"""
import io
import json
import time
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine                                    # noqa: E402
import outfit_video_engine as ov                 # noqa: E402

W, H = ov.W, ov.H


def person(dx: int = 0, facing: str = "front", arms_out: bool = False):
    """A drawn person (body-part labels, 624 x 832) and their pose points: head, neck, top, arms with hands, trousers,
    shoes, a bag beside them."""
    L = np.zeros((H, W), np.uint8)
    cx = W // 2 + dx
    cv2.ellipse(L, (cx, 110), (45, 60), 0, 0, 360, 11 if facing == "front" else 2, -1)   # face, or hair from the back
    cv2.ellipse(L, (cx, 70), (48, 30), 0, 180, 360, 2, -1)                               # hair on top
    cv2.rectangle(L, (cx - 18, 168), (cx + 18, 190), 18, -1)                             # neck
    cv2.rectangle(L, (cx - 80, 190), (cx + 80, 420), 4, -1)                              # top
    ax = 60 if arms_out else 0
    for side in (-1, 1):
        x0 = cx + side * 80
        lab = 14 if side < 0 else 15
        cv2.line(L, (x0, 200), (x0 + side * (20 + ax), 330), lab, 26)                    # upper arm to elbow
        cv2.line(L, (x0 + side * (20 + ax), 330), (x0 + side * (25 + ax), 440), lab, 22) # forearm to wrist
        cv2.circle(L, (x0 + side * (25 + ax), 470), 24, lab, -1)                         # hand
    cv2.rectangle(L, (cx - 75, 420), (cx - 5, 760), 6, -1)                               # trousers
    cv2.rectangle(L, (cx + 5, 420), (cx + 75, 760), 6, -1)
    cv2.rectangle(L, (cx - 80, 760), (cx - 5, 790), 9, -1)                               # shoes
    cv2.rectangle(L, (cx + 5, 760), (cx + 80, 790), 10, -1)
    cv2.rectangle(L, (cx + 140, 400), (cx + 200, 470), ov.BAG, -1)                       # a bag, held apart
    P = [None] * 18
    P[0] = [cx, 115]
    P[1] = [cx, 185]
    P[2], P[5] = [cx - 80, 200], [cx + 80, 200]          # right shoulder on the left of the picture, facing us
    P[3], P[6] = [cx - 100 - ax, 330], [cx + 100 + ax, 330]
    P[4], P[7] = [cx - 105 - ax, 440], [cx + 105 + ax, 440]
    P[8], P[11] = [cx - 40, 420], [cx + 40, 420]
    P[10], P[13] = [cx - 40, 750], [cx + 40, 750]
    return L, P


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + (f"  ({detail})" if str(detail) else ""))
    if not ok:
        raise SystemExit(f"check failed: {name}")


def check_keys():
    frames = [person(facing="front") for _ in range(30)] + [person(facing="back") for _ in range(12)] + \
             [person(facing="front", arms_out=True) for _ in range(39)]
    facts = [ov.frame_facts(L, P) for L, P in frames]
    keys = ov.pick_keys(facts)
    check("a front key frame faces the camera", facts[keys["front"]]["facing"] >= ov.FRONT_FACING, keys)
    check("a back key frame when the person turns round", "back" in keys and 30 <= keys["back"] < 42, keys)
    check("no back key frame when asked not to", "back" not in ov.pick_keys(facts, back=False))
    no_turn = [ov.frame_facts(*person()) for _ in range(81)]
    check("no back key frame when the person never turns", "back" not in ov.pick_keys(no_turn))
    # Walking up to the phone after starting it (the 2026-12-05 video): taller, cut at the bottom, moving. Those
    # frames have the widest shoulders, and the old rule chose one of them.
    walk = [{"facing": 0.75, "head": 0.02, "height": 0.97, "whole": False, "feet": True, "shoulders": 0.33,
             "body": 0.4, "still": 0.62} for _ in range(10)]
    stand = [{"facing": 0.74, "head": 0.01, "height": 0.62, "whole": True, "feet": True, "shoulders": 0.27,
              "body": 0.2, "still": 0.95 - 0.01 * (i % 5)} for i in range(71)]
    k = ov.pick_keys(walk + stand)["front"]
    check("not a frame of walking up to the phone", k >= 10 and (k - 10) % 5 == 0, k)
    L, P = person()
    still = ov.stillness([L, L, person(dx=60)[0]])
    check("stillness: a frame that did not move is still", still[0] == 1.0 and still[2] < 0.9, [round(x, 2) for x in still])
    check("whole: head to feet in the frame", ov.frame_facts(L, P)["whole"])
    cut = L.copy()
    cut[700:] = cut[699]
    check("not whole when cut by the bottom edge", not ov.frame_facts(cut, P)["whole"])
    box = ov.tight_box(L, ov.BIG_W, ov.BIG_H)
    tall = box[3] - box[1]
    check("the key frame is framed as a photo: 3:4, the person about 89 % of it",
          abs((box[2] - box[0]) / tall - 0.75) < 0.01 and abs((790 - 40) * ov.BIG_H / H / tall - 1 / 1.12) < 0.05, box)
    big = cv2.resize(cv2.cvtColor((L * 13).astype(np.uint8), cv2.COLOR_GRAY2BGR), (ov.BIG_W, ov.BIG_H),
                     interpolation=cv2.INTER_NEAREST)
    framed = ov.cut_box(big, box, ov.BIG_W, ov.BIG_H)
    back = ov.put_box(big, framed, box)
    check("framed and put back, the key frame is where it was", np.abs(back.astype(int) - big.astype(int)).mean() < 3,
          round(float(np.abs(back.astype(int) - big.astype(int)).mean()), 2))
    edge = ov.put_box(big, framed, (-100, -50, ov.BIG_W + 100, ov.BIG_H + 50))
    check("a box past the edges is put back without error", edge.shape == big.shape)
    m = ov.key_match(L, L)
    moved = ov.key_match(L, np.roll(L, 60, axis=0))
    check("key match: the same frame matches", m["head"] == 1.0 and m["body"] == 1.0)
    check("key match: a person moved by FLUX.2 does not", moved["head"] < ov.KEY_HEAD_MATCH, moved)


def check_person_only():
    L = np.zeros((832, 624), np.uint8)
    L[100:500, 250:370] = 4                    # the person (a top, say)
    L[300:360, 376:390] = 14                   # a hand, parted from the body by a 6 px gap
    L[660:720, 280:420] = 9                    # a wooden stand far below, read as a shoe (2026-12-06)
    C = ov.person_only(L)
    check("something far below the feet goes back to the room", (C[660:720, 280:420] == 0).all())
    check("a hand parted by a thin gap stays", (C[300:360, 376:390] == 14).all())
    check("the person is untouched", (C[100:500, 250:370] == 4).all())
    check("one piece alone is left as it is", (ov.person_only(L * (np.arange(832)[:, None] < 600)) ==
                                               L * (np.arange(832)[:, None] < 600)).all())


def check_mask():
    L, P = person()
    m = ov.change_mask(L, P)
    face_core = cv2.erode((L == 11).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    check("the face never changes", not (m & face_core).any())
    check("the hair never changes", not (m & cv2.erode((L == 2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).any())
    check("the top, trousers and shoes may change", m[300, W // 2] and m[600, W // 2 - 40] and m[775, W // 2 + 40])
    check("the neck may change (collars)", m[180, W // 2])
    hand = (W // 2 - 105, 470)
    check("the hands never change", not m[hand[1], hand[0]], f"hand at {hand}")
    check("the forearm may change (sleeves)", m[400, W // 2 - 103])
    check("the room beside the head never changes", not m[110, W // 2 - 80])
    check("the room just past the trousers may change (looser clothes)", m[600, W // 2 + 85])
    check("the room far from the body never changes", not m[600, 30])
    check("the bag never changes", not (m & (L == ov.BAG)).any())
    empty = ov.change_mask(np.zeros((H, W), np.uint8), [None] * 18)
    check("an empty frame has no mask", not empty.any())
    no_pose = ov.change_mask(L, [None] * 18)
    check("without pose points the hands are not kept, the rest works", no_pose[300, W // 2] and not no_pose[110, W // 2 - 80])


def check_hand_room():
    L, P = person()
    m = ov.envelope_mask(L, P)
    cx = W // 2
    check("the room beside a hand (past the wrist) is never redrawn (no sleeve flap)", not m[485, cx - 105 - 32])
    check("nor the room just below a hand", not m[500, cx - 105])
    check("the tight mask leaves it too", not ov.change_mask(L, P)[485, cx - 105 - 32])
    check("the room beside the forearm may change (a sleeve wider than the bare arm)", m[400, cx - 105 - 18])
    check("the room beside the trousers below the hand may change (looser trousers)", m[560, cx - 75 - 10])
    check("the hands themselves never change", not m[470, cx - 105])
    no_elbow = list(P)
    no_elbow[3] = no_elbow[6] = None
    check("without an elbow point the room round the hand is left as before",
          not ov.hand_room(L, no_elbow).any())
    # The cuff (2026-12-06, test10: three-quarter sleeves): the bare wrist above the wrist point, and a little room
    # beside it, may be drawn on, so a long sleeve can end in a cuff at the wrist.
    check("the bare wrist just above the hand may change (the cuff covers it)", m[435, cx - 105])
    check("the room close beside the wrist may change (a cuff wider than the wrist)", m[450, cx - 125])
    check("the tight mask frees them too", ov.change_mask(L, P)[435, cx - 105] and ov.change_mask(L, P)[450, cx - 125])
    old = ov.HAND_FROM, ov.CUFF_ROOM
    try:
        ov.HAND_FROM, ov.CUFF_ROOM = -0.15, 0.0
        o = ov.envelope_mask(L, P)
        check("with the old numbers the wrist is kept as before (the old behaviour can come back)",
              not o[435, cx - 105] and not o[450, cx - 125] and not o[485, cx - 137] and o[400, cx - 123])
    finally:
        ov.HAND_FROM, ov.CUFF_ROOM = old


def check_colour():
    assets = HERE.parents[1] / "app" / "src" / "main" / "assets"
    jeans = engine.on_white((assets / "garments/photo/jeans_black_front.webp").read_bytes())
    said = ("a pair of slim, dark grey, slightly faded, medium-weight, smooth denim trousers with a black waistband, "
            "five black belt loops")
    fixed = ov.colour_checked(said, jeans)
    check("black jeans the reader called dark grey and faded are called black", fixed.startswith(
        "a pair of slim, black, medium-weight, smooth denim trousers with a black waistband"), fixed)
    check("words that already say black are left as they are",
          ov.colour_checked("a pair of black jeans with grey stitching", jeans) == "a pair of black jeans with grey stitching")
    navy = next((assets / "garments/real").glob("navy_polo_front*"), None)
    if navy:
        pic = engine.on_white(navy.read_bytes())
        check("a garment with colour in it is left as said", ov.colour_checked("a dark grey polo", pic) == "a dark grey polo")
    tee = next((assets / "garments/real").glob("grey_tee*"), None)
    if tee:
        pic = engine.on_white(tee.read_bytes())
        check("a grey garment called grey is left as said",
              ov.colour_checked("a heather-grey crew-neck T-shirt", pic) == "a heather-grey crew-neck T-shirt")


def check_composite():
    L, P = person()
    m = ov.change_mask(L, P)
    orig = np.full((H, W, 3), 90, np.uint8)
    gen = np.full((H, W, 3), 200, np.uint8)
    gen[:, :, 2] = 40
    out = ov.composite(orig, gen, m, L, L)
    far = ~(cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    check("outside the mask the frame is its own", np.abs(out[far].astype(int) - 90).max() == 0)
    check("on the body inside the mask it is VACE's", abs(int(out[300, W // 2, 0]) - 200) <= 13)
    room = m & (L == 0)
    room_core = cv2.erode(room.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    check("the room inside the mask stays the frame's own", room_core.any() and np.abs(out[room_core].astype(int) - 90).max() <= 2)


def check_words():
    words = {"top": "a navy blue short-sleeved polo shirt", "bottom": "a pair of khaki chinos with belt loops",
             "shoe": "a pair of brown brogues"}
    text = engine.flux2_instruction(words, True, True, True, False, outfit=True)
    check("FLUX.2's instruction comes from engine.py", text.startswith("Dress the person in image 1 in the outfit"))
    prompt = ov.vace_prompt(words)
    check("VACE's prompt names all three", all(w in prompt for w in words.values()), prompt[:80])
    check("VACE's prompt with one garment", "wearing a pair of brown brogues." in ov.vace_prompt({"shoe": words["shoe"]}))
    check("a short-sleeved polo gets no cuff words", "cuffs that lie" not in prompt)
    long_top = ("a long-sleeved waffle-knit raglan top with a crew neck: a light heather-grey body, slate teal-green raglan "
                "sleeves, a matching teal neckband and ribbed teal cuffs at the wrists, and a curved hem; the sleeves are "
                "long and reach the wrists")
    p = ov.vace_prompt({"top": long_top, "bottom": words["bottom"]})
    check("a long-sleeved top with ribbed cuffs gets the flat cuff words",
          "end at the wrists in narrow, flat, close-fitting ribbed knit cuffs" in p and long_top in p, p[-260:])
    check("the cuff words never say rolled", "roll" not in ov.cuff_words(long_top))
    polo = "a pink short-sleeved polo shirt with a flat collar, a two-button placket and ribbed sleeve cuffs"
    check("nor a polo with ribbed sleeve cuffs", ov.cuff_words(polo) == "")
    check("nor a long-sleeved top that names no cuffs", ov.cuff_words("a long-sleeved plain white T-shirt") == "")
    check("plain cuffs are not called ribbed",
          ov.cuff_words("a long-sleeved shirt with buttoned cuffs at the wrists").find("ribbed") == -1 and
          "flat, close-fitting cuffs" in ov.cuff_words("a long-sleeved shirt with buttoned cuffs at the wrists"))


def check_fixes3():
    """2026-12-07 (after the six phone runs): V1's black shirt (old print and wing cuffs from FLUX.2's key frames),
    the beard VACE greyed, and the old tee's red trim left at the shoulders."""
    assets = HERE.parents[1] / "app" / "src" / "main" / "assets"
    cat = {g["id"]: g for g in json.loads((assets / "garments/photo/catalog.json").read_text(encoding="utf-8"))["garments"]}
    shirt = cat["shirt_black_buttondown"]["describe"]
    # The jeans have no catalogue words: the reader's words for them in V1 (its info.json).
    jeans = ("a pair of straight-fit, light blue denim trousers with a smooth surface, five metal rivets, a brass zip, a "
             "brass button, two front pockets with stitching in dark blue thread, and belt loops in dark blue thread")
    words = {"top": shirt, "bottom": jeans,
             "shoe": next(x for x in json.loads((assets / "shoes/catalog.json").read_text(encoding="utf-8"))["shoes"]
                          if x["id"] == "shoe_chappal_brown")["describe"]}
    text = engine.flux2_instruction(words, True, True, True, False, outfit=True)
    told = ov.video_instruction(text, shirt)
    check("the black shirt is told its cuffs are buttoned shut, and no 'no cuffs' beside it",
          "cuffs are buttoned shut" in told and "no cuffs" not in told and "no old sleeve, cuff or collar" in told)
    check("and FLUX.2's instruction stays within its words", len(told.split()) <= engine.MAX_INSTRUCTION_WORDS,
          len(told.split()))
    for gid in ("waffle_tan", "raglan_grey_teal", "stripe_olive", "polo_stripe_black_white", "porsche_tee_brown"):
        w = {**words, "top": cat[gid]["describe"]}
        t = engine.flux2_instruction(w, True, True, True, False, outfit=True)
        check(f"{gid}: told exactly as before", ov.video_instruction(t, w["top"]) == t)
    on_white = lambda gid: engine.on_white((assets / "garments/photo" / cat[gid]["front"]).read_bytes())
    check("the black shirt is plain and dark", ov.dark_plain(on_white("shirt_black_buttondown")))
    for gid in ("waffle_tan", "raglan_grey_teal", "stripe_olive", "polo_stripe_black_white", "porsche_tee_brown",
                ):
        check(f"{gid} is not (its key frames are dressed as before)", not ov.dark_plain(on_white(gid)))

    # The old top made flat for FLUX.2: a printed top (a light V on dark), the face and the room untouched.
    L = np.zeros((ov.BIG_H, ov.BIG_W), np.uint8)
    cv2.ellipse(L, (384, 160), (70, 90), 0, 0, 360, 11, -1)
    cv2.rectangle(L, (260, 260), (508, 640), 4, -1)
    cv2.rectangle(L, (220, 270), (258, 560), 14, -1)
    img = np.full((ov.BIG_H, ov.BIG_W, 3), 200, np.uint8)
    img[L == 11] = (150, 170, 210)
    img[L == 4] = (60, 60, 60)
    cv2.fillPoly(img, [np.array([[270, 280], [384, 450], [498, 280], [470, 280], [384, 400], [298, 280]])], (170, 170, 170))
    img[L == 14] = (140, 160, 200)
    pic = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    flat = cv2.imdecode(np.frombuffer(ov.plain_old_top(pic, L), np.uint8), cv2.IMREAD_COLOR)
    inner = cv2.erode((L == 4).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    check("the old top's print is gone: one flat colour", flat[inner].std(0).max() < 3, flat[inner].std(0))
    check("the face, arm and room are as they were",
          np.abs(flat[(L == 11) & (cv2.erode((L == 11).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)].astype(int) - (150, 170, 210)).max() < 14
          and np.abs(flat[10:200, 10:150].astype(int) - 200).max() < 6
          and np.abs(flat[300:540, 228:250].astype(int) - (140, 160, 200)).max() < 8)
    check("a picture with no top is left as it is", ov.plain_old_top(pic, np.zeros_like(L)) == pic)

    # box_labels cuts the labels as cut_box cuts the picture.
    lab = np.zeros((ov.H, ov.W), np.uint8)
    lab[300:600, 200:420] = 4
    box = ov.tight_box(lab, ov.BIG_W, ov.BIG_H)
    big = cv2.resize(np.where(lab[..., None] == 4, 255, 0).astype(np.uint8).repeat(3, 2), (ov.BIG_W, ov.BIG_H),
                     interpolation=cv2.INTER_NEAREST)
    cut = ov.cut_box(big, box, ov.BIG_W, ov.BIG_H)[..., 0] > 127
    lb = ov.box_labels(lab, box, ov.BIG_W, ov.BIG_H) == 4
    check("the key frame's labels line up with the key frame", lb.shape == cut.shape and (lb ^ cut).mean() < 0.01,
          (lb ^ cut).mean())

    # The put-back's mends: a beard called neck, greyed by VACE; red trim called room at the shoulder.
    Lp, Pp = person()
    Lp[166:182, W // 2 - 30:W // 2 + 30] = ov.NECK      # the beard just below the chin, called neck
    m = ov.change_mask(Lp, Pp)
    orig = np.full((H, W, 3), 225, np.uint8)            # the room
    orig[(Lp != 0)] = (60, 60, 70)                       # the old top and the rest of the body, dark
    orig[Lp == 11] = (170, 130, 110)                     # the face
    orig[166:182, W // 2 - 30:W // 2 + 30] = (35, 33, 34)   # the beard: dark and colourless
    trim = np.zeros((H, W), bool)
    trim[183:190, W // 2 + 85:W // 2 + 105] = True       # the old tee's red trim, beside the shoulder, called room
    orig[trim] = (200, 40, 40)
    gen = np.full((H, W, 3), 225, np.uint8)
    gen[Lp != 0] = (20, 20, 20)                          # VACE: a black top
    gen[166:182, W // 2 - 30:W // 2 + 30] = (128, 128, 130)   # its grey on the beard
    gen[Lp == 11] = (170, 130, 110)
    plain = ov.composite(orig, gen, m, Lp, Lp)
    beard = np.zeros((H, W), bool)
    beard[168:180, W // 2 - 18:W // 2 + 18] = True
    beard &= m
    check("(the beard called neck is inside the mask)", beard.any())
    check("the beard is the frame's own, not VACE's grey", beard.any() and np.abs(plain[beard].astype(int) - 35).max() < 15,
          plain[beard].mean(0) if beard.any() else None)
    frames = [orig.copy() for _ in range(6)]
    room_only = np.full((H, W, 3), 225, np.uint8)
    plate = ov.room_plate([room_only] * 12, [np.zeros((H, W), np.uint8)] * 12)
    check("a still camera gives a room plate", plate is not None and np.isfinite(plate).all())
    fixed = ov.composite(orig, gen, m, Lp, Lp, plate=plate)
    in_zone = trim & ~m
    check("(the trim is outside the mask)", in_zone.any())
    check("without a plate the trim stays (as before)", np.abs(plain[in_zone].astype(int) - (200, 40, 40)).max() < 30)
    check("with it the trim becomes the room", np.abs(fixed[in_zone].astype(int) - 225).max() < 30,
          fixed[in_zone].mean(0))
    hair = np.zeros((H, W), bool)
    hair[60:70, W // 2 + 55:W // 2 + 70] = True          # dark hair just past the hair's label: never the room
    orig2 = orig.copy()
    orig2[hair] = (30, 28, 30)
    kept = ov.composite(orig2, gen, m, Lp, Lp, plate=plate)
    check("dark hair past the hair's label is never made the room", np.abs(kept[hair].astype(int) - 30).max() < 10)
    rest = ~(cv2.dilate((trim | beard).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    check("nothing else changes", np.abs(fixed[rest].astype(int) - plain[rest].astype(int)).max() <= 2)
    moved = []
    rng = np.random.default_rng(1)
    for k in range(12):
        f = (rng.integers(0, 255, (H, W, 3))).astype(np.uint8)
        moved.append(f)
    check("a moving camera gives no plate", ov.room_plate(moved, [np.zeros((H, W), np.uint8)] * 12) is None)

    # FLUX.2 gets the flat key frame when the new top is plain and dark; keep() gets the key frame as it is.
    real_cls, real_fn = ov.modal.Cls, ov.modal.Function
    try:
        calls = Calls()
        install_photo_engine(calls)
        black = engine.on_white((assets / "garments/photo" / cat["shirt_black_buttondown"]["front"]).read_bytes())
        g = {"top": {"front": black, "back": None, "cut": True, "words": shirt}}
        out = ov.dress_key_frames({"front": pic}, g, lambda t: None, tucked="no", labels={"front": L})
        flux = [a for n, a in calls.log if n == "flux"]
        keep = [a for n, a in calls.log if n == "keep"]
        check("a plain dark top: FLUX.2 is given the old top made flat", flux and flux[0][0] != pic
              and "key_front_flat.jpg" in out["files"])
        check("and keep() the key frame as it is", keep and keep[0][0] == pic)
        check("and the cuff words are in FLUX.2's instruction", "cuffs are buttoned shut" in out["instructions"]["front"])
        calls.log.clear()
        g = {"top": {"front": on_white("waffle_tan"), "back": None, "cut": True, "words": cat["waffle_tan"]["describe"]}}
        out = ov.dress_key_frames({"front": pic}, g, lambda t: None, tucked="no", labels={"front": L})
        flux = [a for n, a in calls.log if n == "flux"]
        check("another top: FLUX.2 is given the key frame as before", flux and flux[0][0] == pic
              and "key_front_flat.jpg" not in out["files"])
    finally:
        ov.modal.Cls, ov.modal.Function = real_cls, real_fn


def png(colour, size=(300, 400)):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "PNG")
    return buf.getvalue()


def jpeg_like(data: bytes, colour) -> bytes:
    """A JPEG the size of [data] (a picture), all [colour]: FLUX.2's and keep's stand-in."""
    size = Image.open(io.BytesIO(data)).size
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "JPEG")
    return buf.getvalue()


class Calls:
    """Stand-ins for the photo engine's deployed pieces: they record how they were called."""

    def __init__(self):
        self.log = []

    def fn(self, name, result):
        calls = self

        class Method:
            def remote(self, *args, **kwargs):
                calls.log.append((name, args))
                return result(*args) if callable(result) else result

            def spawn(self, *args, **kwargs):
                raise AssertionError("not expected")
        return Method()


def install_photo_engine(calls: Calls):
    class FakeFramer:
        garment = calls.fn("garment", lambda pic, kind: pic)
        outfit = calls.fn("outfit", lambda top, bottom: png((10, 20, 30)))
        keep = calls.fn("keep", lambda photo, raw, items: jpeg_like(photo, (0, 0, 255)))

    class FakeFlux:
        dress = calls.fn("flux", lambda photo, items, embeds: jpeg_like(photo, (255, 0, 0)))

    cls = {"Framer": lambda: FakeFramer(), "FluxDresser": lambda: FakeFlux()}
    fns = {"flux2_describe_pair": calls.fn("describe", lambda f, b, k: {"front": f"the {k} front", "back": f"the back of the {k}"}),
           "flux2_tucked": calls.fn("tucked", False),
           "flux2_prompt": calls.fn("prompt", lambda text: b"embeds:" + text[:20].encode())}

    class FakeCls:
        @staticmethod
        def from_name(app, name):
            assert app == ov.PHOTO_ENGINE, app
            return cls[name]

    class FakeFunction:
        @staticmethod
        def from_name(app, name):
            assert app == ov.PHOTO_ENGINE, app
            return fns[name]
    ov.modal.Cls = FakeCls
    ov.modal.Function = FakeFunction


def check_key_frames():
    real_cls, real_fn = ov.modal.Cls, ov.modal.Function
    try:
        calls = Calls()
        install_photo_engine(calls)
        big = jpeg_like(png((1, 1, 1), (ov.BIG_W, ov.BIG_H)), (120, 120, 120))
        garments = {"top": {"front": png((0, 0, 128)), "back": png((0, 0, 100)), "cut": True, "words": "a navy polo"},
                    "bottom": {"front": png((200, 180, 120)), "back": None, "cut": False, "words": None},
                    "shoe": {"front": png((90, 50, 20)), "back": None, "cut": True, "words": "brown brogues"}}
        out = ov.dress_key_frames({"front": big, "back": big}, garments, lambda t: None)
        names = [n for n, _ in calls.log]
        check("only the uncut garment is cut out", names.count("garment") == 1)
        check("the top (it has a back) and the trousers (no words) are described, the shoes are not",
              names.count("describe") == 2)
        check("the front key frame's words are the catalogue's where given",
              out["words"]["front"]["top"] == "a navy polo" and out["words"]["front"]["bottom"] == "the bottom front")
        check("the back key frame gets the back's own words", out["words"]["back"]["top"] == "the back of the top")
        check("an outfit picture per side (untucked top over trousers)", names.count("outfit") == 2)
        flux = [a for n, a in calls.log if n == "flux"]
        check("FLUX.2 dresses both key frames", len(flux) == 2)
        check("FLUX.2 gets the outfit picture then the shoes", all(len(a[1]) == 2 for a in flux))
        check("both key frames are kept (face and room put back)", names.count("keep") == 2 and "front" in out and "back" in out)
        check("the instruction is the outfit one", "the outfit from image 2" in out["instructions"]["front"])
        check("the garment pictures go to VACE", len(out["refs"]) == 3)
        check("by default (auto) the reader is asked how the top is worn", names.count("tucked") == 1)
        calls.log.clear()
        started = []
        out = ov.dress_key_frames({"front": big}, garments, lambda t: None, tucked="yes", on_dress=lambda: started.append(1))
        names = [n for n, _ in calls.log]
        check("the user's choice (tucked in) asks no reader", "tucked" not in names and out["tucked"] is True)
        check("and is in the instruction, with no outfit picture", "tucked in" in out["instructions"]["front"]
              and "outfit" not in names, out["instructions"]["front"][:120])
        check("the early starts are called as FLUX.2 starts dressing", started == [1])
        calls.log.clear()
        out = ov.dress_key_frames({"front": big}, garments, lambda t: None, tucked="no")
        names = [n for n, _ in calls.log]
        check("the user's choice (worn out) asks no reader and lays out the outfit", "tucked" not in names
              and out["tucked"] is False and "outfit" in names)
        calls.log.clear()
        text = ov.outfit_text(garments, lambda t: None, "no", None, ("front", "back"), ("front",))
        names = [n for n, _ in calls.log]
        check("the words are made with no key frame: described, laid out, the front read",
              names.count("describe") == 2 and names.count("outfit") == 2 and names.count("prompt") == 1
              and "flux" not in names and set(text["instructions"]) == {"front", "back"} and set(text["embeds"]) == {"front"})
        calls.log.clear()
        left = []
        out = ov.dress_key_frames({"front": big, "back": big}, garments, lambda t: None, tucked="no", text=text,
                                  on_dressed=left.append)
        names = [n for n, _ in calls.log]
        check("words made early are not made again; the back instruction is read as it is wanted",
              "describe" not in names and "outfit" not in names and names.count("prompt") == 1
              and names.count("flux") == 2 and "back" in out)
        check("each key frame coming back is counted down (1 then 0)", sorted(left) == [0, 1], left)
        calls.log.clear()
        out = ov.dress_key_frames({"front": big}, garments, lambda t: None, tucked="no", text=text)
        check("a front-only video keeps only the front's words and outfit picture",
              set(out["instructions"]) == {"front"} and "outfit_back.png" not in out["files"]
              and "outfit_front.png" in out["files"])
    finally:
        ov.modal.Cls, ov.modal.Function = real_cls, real_fn


def check_job():
    """dress_video from start to end with stand-ins: a turning person, dressed red by FLUX.2 and green by VACE."""
    tmp = Path(tempfile.mkdtemp())
    saved = {k: getattr(ov, k) for k in ("RUNS_ROOT", "prepare", "Preparer", "VaceDresser", "runs", "dress_key_frames",
                                         "video_seconds", "warm_up", "flux_class", "reader_needed", "outfit_text",
                                         "VACE_LOAD_S", "STEP_SECONDS", "progress")}
    try:
        ov.RUNS_ROOT = str(tmp)
        frames = [person(dx=i // 4, facing="back" if 40 <= i < 50 else "front") for i in range(ov.FRAMES)]
        colours = {0: (40, 40, 40), 2: (30, 20, 10), 4: (60, 80, 140), 6: (70, 70, 90), 9: (20, 20, 20),
                   10: (20, 20, 20), 11: (200, 160, 140), 14: (200, 160, 140), 15: (200, 160, 140), 18: (190, 150, 130),
                   ov.BAG: (120, 40, 40)}

        def picture(L):
            rgb = np.zeros((H, W, 3), np.uint8)
            for lab, c in colours.items():
                rgb[L == lab] = c
            return rgb

        events = []                                # what started, in order

        class Prepare:
            def remote(self, video, run):
                events.append("read")
                folder = tmp / run
                folder.mkdir(parents=True)
                for i, (L, P) in enumerate(frames):
                    rgb = picture(L)
                    cv2.imwrite(str(folder / f"person_{i:03d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(folder / f"big_{i:03d}.jpg"),
                                cv2.cvtColor(cv2.resize(rgb, (ov.BIG_W, ov.BIG_H)), cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(folder / f"labels_{i:03d}.png"), L)
                (folder / "points.json").write_text(json.dumps([P for _, P in frames]))
                return {"fps": 8.1, "seconds": 10.0, "box": [0, 0, W, H], "frame": [W, H]}

        class Read:
            def remote(self, frames, pose=True):
                return self.map([frames])[0]

            def map(self, parts, kwargs=None):
                out = []
                for part in parts:
                    res = []
                    for data in part:
                        g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                        lab = np.where(g[..., 1] > 150, 4, 0).astype(np.uint8)   # VACE's green clothes: a top
                        res.append({"labels": cv2.imencode(".png", lab)[1].tobytes(), "points": [None] * 18})
                    out.append(res)
                return out

        held = []                                  # min_containers asked of the L4s, in order

        class FakePreparer:
            read = Read()

            def update_autoscaler(self, min_containers=0):
                held.append(min_containers)

        seen = {}

        class FakeVace:
            def __init__(self, size):
                seen["size"] = size

            class _Dress:
                def remote(self, run, prompt, refs, steps):
                    folder = tmp / run
                    seen.update(prompt=prompt, refs=len(refs), steps=steps)
                    seen["masks"] = [cv2.imread(str(folder / f"vace_mask_{i:03d}.png"), 0) for i in range(ov.FRAMES)]
                    seen["inputs"] = [cv2.imread(str(folder / f"vace_in_{i:03d}.png")) for i in range(ov.FRAMES)]
                    for i in range(ov.FRAMES):
                        frame = cv2.cvtColor(seen["inputs"][i], cv2.COLOR_BGR2RGB)
                        draw = seen["masks"][i] > 127
                        frame[draw] = (30, 200, 30)                              # VACE draws green clothes
                        cv2.imwrite(str(folder / f"gen_{i:03d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    return {"gpu": "stand-in", "seconds": 1.0, "load_seconds": 0.0, "frames": ov.FRAMES}

            @property
            def dress(self):
                return FakeVace._Dress()

        class FakeRuns:
            def reload(self):
                pass

            def commit(self):
                pass

        def fake_keys(pictures, garments, log, **kw):
            seen["tucked"] = kw.get("tucked")
            seen["text"] = kw.get("text")
            if kw.get("on_dress"):
                kw["on_dress"]()
            for n in range(len(pictures) - 1, -1, -1):
                events.append(f"dressed {n}")
                if kw.get("on_dressed"):
                    kw["on_dressed"](n)
            red = {side: jpeg_like(p, (220, 30, 30)) for side, p in pictures.items()}
            return {"files": {f"key_{s}.jpg": d for s, d in red.items()}, "words": {"front": {"top": "a red top"},
                    "back": {"top": "the back of a red top"}}, "instructions": {}, "tucked": False,
                    "refs": [png((220, 30, 30))], **red}

        ov.prepare, ov.Preparer, ov.VaceDresser = Prepare(), lambda: FakePreparer(), FakeVace
        ov.video_seconds = lambda video: seen.get("length", 9.6)
        ov.warm_up = lambda kind, size="14b", flux=None: events.append(f"warm {kind}")
        ov.flux_class = lambda: "flux"
        ov.reader_needed = lambda garments, tucked: seen.get("reader", True)

        def fake_text(garments, log, tucked="auto", picture=None, sides=("front", "back"), read=("front", "back")):
            events.append(f"words {'+'.join(read)}")
            return {"made early": True}
        ov.outfit_text = fake_text
        ov.VACE_LOAD_S = 0.0                    # the timers fire at once here
        ov.STEP_SECONDS = {"1.3b": 0.0}
        ov.runs, ov.dress_key_frames = FakeRuns(), fake_keys
        job = ov.dress_video._raw_f_            # the plain function, run here (not on Modal)
        steps = []

        class Steps(dict):                      # the progress store, keeping the order things were put in it
            def __setitem__(self, k, v):
                steps.append(v)
                super().__setitem__(k, v)
        ov.progress = Steps()
        result = job(b"video", {"top": {"front": png((220, 30, 30)), "cut": True}},
                     {"size": "1.3b", "steps": 4, "mask": "outline", "job": "jobA"})
        info, files = result["info"], result["files"]
        check("a job from the app reports its steps as it goes, never backwards",
              steps == ["preparing your video", "dressing the video", "making the video"]
              and ov.progress.get("jobA") == "making the video", steps)
        def at(name):
            return events.index(name) if name in events else 99
        check("a new outfit: its words (front and back) are read with the video, FLUX.2 waits for the video",
              "words front+back" in events and at("warm flux") > at("read") and events.count("warm flux") == 2, events)
        check("and get to the key frames", seen.get("text") == {"made early": True})
        check("one L4 when the first key frame is back, VACE when all are",
              at("dressed 1") < at("warm vace") and at("dressed 0") < at("warm vace") and held[:1] == [1], (events, held))
        time.sleep(0.1)
        check("the new top is worn out unless the user chose otherwise", seen.get("tucked") == "no", seen.get("tucked"))
        check("the L4s held ready are let go at the end", held and held[-1] == 0, held)
        check("a cost estimate comes with the result", isinstance(info.get("cost", {}).get("dollars"), float)
              and json.loads(files["info.json"]).get("cost"), info.get("cost"))
        check("the job ends with the videos", all(n in files for n in ("dressed.mp4", "side_by_side.mp4", "vace_raw.mp4",
                                                                      "mask.mp4", "original.mp4", "info.json")))
        check("front and back key frames chosen", set(info["keys"]) == {"front", "back"} and 40 <= info["keys"]["back"] < 50,
              info["keys"])
        check("VACE gets the size, steps, prompt and references", seen["size"] == "1.3b" and seen["steps"] == 4
              and seen["refs"] == 1 and "a red top" in seen["prompt"])
        k = info["keys"]["front"]
        check("the key frames have no mask (kept as dressed)", seen["masks"][k].max() == 0)
        check("the key frames go in dressed", tuple(seen["inputs"][k][300, ov.GEN_W // 2][::-1]) == (220, 30, 30)
              or abs(int(seen["inputs"][k][300, ov.GEN_W // 2][2]) - 220) < 12)
        other = (k + 5) % ov.FRAMES
        check("the other frames are grey where VACE draws", (seen["inputs"][other][seen["masks"][other] > 127] == 128).all())
        check("VACE's input is its own size", seen["inputs"][other].shape[:2] == (ov.GEN_H, ov.GEN_W))
        cap = cv2.VideoCapture(str(_write(tmp / "dressed.mp4", files["dressed.mp4"])))
        n, ok, frame = 0, True, None
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frame = f if n == other else frame
            n += 1
        check("the dressed video has every frame", n == ov.FRAMES, n)
        L, _ = frames[other]
        y, x = 300, int(np.median(np.where(L[300] == 4)[0]))
        check("the dressed video shows the new clothes", frame is not None and frame[y, x, 1] > 150 and frame[y, x, 2] < 90,
              frame[y, x] if frame is not None else None)
        check("and the face as it was", abs(int(frame[110, x, 2]) - 200) < 25, frame[110, x])
        print(f"      (stand-in run: {info['seconds']})")
        # A re-test on the same frames with the loose mask: nothing read again, no FLUX.2, a bigger mask.
        outline_area = sum(int((m > 127).sum()) for m in seen["masks"])

        class NoPrepare:
            def remote(self, video, run):
                raise AssertionError("the video was read again")
        ov.prepare = NoPrepare()

        def no_keys(pictures, garments, log):
            raise AssertionError("FLUX.2 was asked again")
        ov.dress_key_frames = no_keys
        seen.clear()
        again = job(b"", {"top": {"front": png((220, 30, 30)), "cut": True}},
                    {"size": "1.3b", "steps": 4, "mask": "loose", "reuse_run": info["run"]})
        check("a re-test reuses the frames and key frames", again["info"].get("frames_from") == info["run"]
              and again["info"].get("key_frames_reused") and "dressed.mp4" in again["files"])
        check("and draws in the loose mask", again["info"].get("mask") == "envelope_mask"
              and sum(int((m > 127).sum()) for m in seen["masks"]) > outline_area)
        # A run stopped after VACE (no out/info.json) finished from its saved VACE frames: no VACE, no key check.
        (tmp / info["run"] / "out" / "info.json").unlink()

        class NoVace:
            def __init__(self, size):
                raise AssertionError("VACE was asked again")
        ov.VaceDresser = NoVace
        events.clear()
        done = job(b"video", {"top": {"front": png((220, 30, 30)), "cut": True}},
                   {"size": "1.3b", "steps": 4, "mask": "outline", "reuse_run": info["run"], "finish": True})
        check("a stopped run is finished from its VACE frames (no VACE, no FLUX.2, no video read)",
              done["info"]["vace"] == {"reused_from": info["run"]} and "dressed.mp4" in done["files"]
              and "warm vace" not in events and "read" not in events, events)
        check("its frame rate comes from the video when the stopped run saved none",
              abs(done["info"]["video"]["fps"] - ov.FRAMES / 9.6) < 0.01, done["info"]["video"])
        ov.VaceDresser = FakeVace
        try:
            job(b"", {"top": {"front": png((1, 2, 3)), "cut": True}}, {"reuse_run": info["run"]})
            check("a re-test with an outfit not dressed before stops before FLUX.2", False)
        except ov.VideoProblem as e:
            check("a re-test with an outfit not dressed before stops before FLUX.2", True, e)
        ov.prepare = Prepare()
        try:
            job(b"", {"top": {"front": png((220, 30, 30)), "cut": True}},
                {"size": "1.3b", "steps": 4, "reuse_run": info["run"], "tucked": "yes"})
            check("a tucked-in choice does not reuse the key frames dressed worn out", False)
        except ov.VideoProblem as e:
            check("a tucked-in choice does not reuse the key frames dressed worn out", True, e)
        # 2026-12-07: a finished run put back again with no key frames in the store (the phone's pictures make
        # another key): the words come from its info.json; and a reuse asked for fresh key frames dresses them.
        shutil.rmtree(tmp / "keyframes", ignore_errors=True)
        ov.VaceDresser = NoVace
        ov.dress_key_frames = no_keys
        again2 = job(b"", {"top": {"front": png((5, 6, 7)), "cut": True}},
                     {"size": "1.3b", "steps": 4, "reuse_run": done["info"]["run"], "finish": True})
        check("a finished run is put back again with no key frames stored (its saved words)",
              "dressed.mp4" in again2["files"] and again2["info"]["vace"] == {"reused_from": done["info"]["run"]}
              and again2["info"].get("words") == done["info"].get("words"), again2["info"].get("words"))
        ov.VaceDresser = FakeVace
        asked = []

        def fresh_keys(pictures, garments, log, **kw):
            asked.append(kw.get("labels"))
            return fake_keys(pictures, garments, log, **kw)
        ov.dress_key_frames = fresh_keys
        fresh = job(b"", {"top": {"front": png((220, 30, 30)), "cut": True}},
                    {"size": "1.3b", "steps": 4, "reuse_run": info["run"], "fresh_keys": True})
        check("a reuse asked for fresh key frames dresses them, with each key frame's labels",
              len(asked) == 1 and asked[0] and all(v.shape == (ov.BIG_H, ov.BIG_W) for v in asked[0].values())
              and "dressed.mp4" in fresh["files"], asked)
        ov.dress_key_frames = no_keys
        events.clear()
        held.clear()
        ov.prepare, ov.dress_key_frames = Prepare(), fake_keys
        seen["reader"] = False
        job(b"video", {"top": {"front": png((90, 30, 30)), "cut": True}}, {"size": "1.3b", "steps": 4})
        check("an outfit read before: FLUX.2 starts before the video is read, the back's machine after",
              events.index("warm flux") < events.index("read") < len(events) - 1 - events[::-1].index("warm flux")
              and events.count("warm flux") == 2 and "words front" in events, events)
        seen.pop("reader")
        events.clear()
        seen["length"] = 30.0
        try:
            job(b"video", {"top": {"front": png((220, 30, 30)), "cut": True}}, {"size": "1.3b", "steps": 4})
            check("a video too long stops before any GPU starts", False)
        except ov.VideoProblem as e:
            check("a video too long stops before any GPU starts", events == [], (e, events))
        seen.pop("length")
        # Once more, with FLUX.2's own key frame (raw) not lining up: the job stops before VACE.
        def moved_keys(pictures, garments, log, **kw):
            out = fake_keys(pictures, garments, log)
            out["files"].update({f"key_{s}_raw.jpg": jpeg_like(p, (0, 0, 0)) for s, p in pictures.items()})
            return out
        ov.dress_key_frames = moved_keys
        seen.clear()
        stopped = job(b"video", {"top": {"front": png((10, 30, 30)), "cut": True}}, {"size": "1.3b", "steps": 4})
        check("a moved key frame stops the job before VACE", "stopped" in stopped["info"] and "size" not in seen
              and "dressed.mp4" not in stopped["files"], stopped["info"].get("key_frame_match"))
    finally:
        for k, v in saved.items():
            setattr(ov, k, v)
        shutil.rmtree(tmp, ignore_errors=True)


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def check_app_jobs():
    """The app's way in, with no FastAPI and no Modal: the steps it shows, one job per video and outfit, one job at a
    time, and how a job ends (run_app_job with stand-ins for dress_video)."""
    lines = {"run-20261206-115728-5e84: reading the video (10.0 s)": "preparing your video",
             "preparing the clothes": "preparing your video",
             "dressing the key frames": "dressing the key frames",
             "VACE 14b-fast dressing the video (6 steps)": "dressing the video",
             "putting the room, face and hands back": "making the video",
             "key frames: {'front': 10, 'back': 56}": None,
             "FLUX.2 kept the person in place: {'front': {'head': 0.75}}": None,
             "key frames dressed before for this video and outfit: reused (ab12.pkl)": None}
    check("test13's log lines give the app's steps", all(ov.app_stage(t) == want for t, want in lines.items()),
          {t[:30]: ov.app_stage(t) for t in lines})
    store = {}
    ov.report_stage("j", "putting the room, face and hands back", store)
    ov.report_stage("j", "reading the video", store)
    check("a step never goes backwards", store == {"j": "making the video"}, store)
    ov.report_stage("k", "key frames: {}", store)
    check("a line that begins no step changes nothing", "k" not in store)

    clock = [1000.0]
    spawned = []
    store, steps = {}, {}
    jobs = ov.AppJobs(store, lambda jid, video, garments: spawned.append((jid, video, garments)), steps=steps,
                      now=lambda: clock[0])
    check("no job without the video", jobs.start({"session": "s1", "top": "navy_polo"})[0] == 400)
    check("a video over 80 MB is refused", jobs.put_video("big", b"x" * 80_000_001)[0] == 413)
    jobs.put_video("s1", b"video one")
    check("no job without a garment", jobs.start({"session": "s1"}) == (400, {"error": "no garment chosen"}))
    check("no job with a garment not sent", jobs.start({"session": "s1", "top": "navy_polo"})[0] == 400)
    check("only front and back pictures", jobs.put_garment("navy_polo", "side", b"p")[0] == 404)
    for gid, face in (("navy_polo", "front"), ("navy_polo", "back"), ("jeans_black", "front"), ("shoe_boat_red", "front")):
        jobs.put_garment(gid, face, f"{gid} {face}".encode())
    q = {"session": "s1", "top": "navy_polo", "top_words": "a navy polo", "bottom": "jeans_black",
         "shoe": "shoe_boat_red", "shoe_words": "red boat shoes", "top_name": "Navy Polo"}
    code, body = jobs.start(q)
    check("a job starts", code == 200 and len(spawned) == 1 and spawned[0][0] == body["job"], (code, body))
    jid, video, garments = spawned[0]
    check("it gets the video and the three garments, as the PC runner sends them",
          video == b"video one" and set(garments) == {"top", "bottom", "shoe"}
          and garments["top"] == {"front": b"navy_polo front", "back": b"navy_polo back", "cut": True,
                                  "words": "a navy polo", "id": "navy_polo"}
          and garments["bottom"]["back"] is None and garments["bottom"]["words"] is None
          and garments["shoe"]["words"] == "red boat shoes", garments.get("top"))
    check("asking twice gives the same job, and nothing more is started",
          jobs.start(q) == (200, {"job": jid}) and len(spawned) == 1)
    jobs.put_video("s2", b"video two")
    check("another job while one runs is refused (busy)",
          jobs.start({"session": "s2", "top": "navy_polo"}) == (409, {"error": ov.BUSY_MESSAGE}) and len(spawned) == 1)
    check("health can tell it is busy", jobs.running() == jid)
    code, st = jobs.status(jid)
    check("a new job's status", code == 200 and st["state"] == "running" and st["stage"] == "starting", st)
    steps[jid] = "dressing the key frames"
    check("the status shows the job's step", jobs.status(jid)[1]["stage"] == "dressing the key frames")
    check("no files before it is done", jobs.file(jid, "dressed.mp4") is None)
    check("the store's own entry is not a job", jobs.status(ov.ACTIVE)[0] == 404 and jobs.status("nope")[0] == 404)

    # run_app_job: how a job ends.
    class Call:
        def __init__(self, result=None, error=None):
            self.result, self.error, self.cancelled = result, error, False

        def get(self, timeout):
            if self.error:
                raise self.error
            return self.result

        def cancel(self):
            self.cancelled = True
    released = []
    run_info = {"run": "run-x", "seconds": {"total": 300.0}, "cost": {"dollars": 0.9}}
    done = Call({"files": {n: b"." for n in ("dressed.mp4", "original.mp4", "side_by_side.mp4", "mask.mp4")},
                 "info": run_info})
    ov.run_app_job(jid, b"v", {}, store=store, start=lambda: done, release=lambda: released.append(1))
    r = store[jid]
    check("a finished job: done, with where its three app files are",
          r["state"] == "done" and r["files"] == {n: f"{ov.RUNS_ROOT}/run-x/out/{n}" for n in ov.APP_FILES}
          and not released, r)
    check("the app can fetch them, and nothing else", jobs.file(jid, "dressed.mp4") == f"{ov.RUNS_ROOT}/run-x/out/dressed.mp4"
          and jobs.file(jid, "mask.mp4") is None and jobs.file(jid, "../info.json") is None)
    check("once done, another job may start", jobs.running() is None
          and jobs.start({"session": "s2", "top": "navy_polo"})[0] == 200 and len(spawned) == 2)
    jid2 = spawned[1][0]

    def ends(call, timeouts=(TimeoutError,)):
        released.clear()
        ov.run_app_job(jid2, b"v", {}, store=store, start=lambda: call, release=lambda: released.append(1),
                       limit=780, timeouts=timeouts)
        return store[jid2]
    stopped = ends(Call({"files": {"info.json": b"{}"}, "info": {"run": "run-y", "stopped": "moved"}}))
    check("FLUX.2 moved the person: an error the user can act on", stopped["state"] == "error"
          and stopped["error"] == ov.STOPPED_MESSAGE and released == [1], stopped)
    slow = Call(error=TimeoutError())
    r = ends(slow)
    check("past the limit: stopped, its machines let go, and said so", slow.cancelled and released == [1]
          and r["state"] == "error" and "13 minutes" in r["error"], r)
    r = ends(Call(error=ov.VideoProblem("The video is 12 seconds long. Choose one of 10 seconds or less.")))
    check("a problem with the video is shown as it is", r["error"].startswith("The video is 12 seconds long"), r)
    r = ends(Call(error=RuntimeError("Traceback...\nCUDA out of memory")))
    check("any other failure: its last line", r["error"] == "The engine stopped: CUDA out of memory", r)
    clock[0] += ov.STALE_S + 1
    store[jid2] = {**store[jid2], "state": "running"}
    check("a job that died silently does not hold the engine forever",
          jobs.running() is None and jobs.status(jid2)[1]["state"] == "error")
    check("the app's settings are tests 12 and 13's", ov.APP_SETTINGS["size"] == "14b-fast"
          and ov.APP_SETTINGS["steps"] == 6 and ov.APP_SETTINGS["tucked"] == "no" and ov.APP_SETTINGS["mask"] == "loose")


def check_runner():
    import outfit_video_run as run
    items = run.catalogue()
    kinds = {v[0] for v in items.values()}
    check("the runner finds the catalogue's tops, bottoms and shoes", kinds == {"top", "bottom", "shoe"}, len(items))
    check("every catalogue picture exists", all(v[1].exists() and (v[2] is None or v[2].exists()) for v in items.values()))


if __name__ == "__main__":
    check_keys()
    check_person_only()
    check_mask()
    check_hand_room()
    check_colour()
    check_composite()
    check_words()
    check_fixes3()
    check_key_frames()
    check_job()
    check_app_jobs()
    check_runner()
    print("all checks passed")
