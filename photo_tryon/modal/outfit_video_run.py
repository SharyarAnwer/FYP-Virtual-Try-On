"""Runs the full-outfit video pipeline (outfit_video_engine.py) on one video, from this computer, and saves what it
made in a folder: dressed.mp4, side_by_side.mp4, the key frames FLUX.2 dressed, VACE's own output, the masks and
info.json (what each step was told and how long it took).

The garments are the app's own catalogue pictures (app/src/main/assets), by id, as the phone sends them:

    python outfit_video_run.py <video.mp4> --top shirt_black_buttondown --bottom khaki_chinos --shoe shoe_slipon_brown
    python outfit_video_run.py <video.mp4> ... --size 1.3b        the small VACE: a cheap check that all connects
    python outfit_video_run.py <video.mp4> ... --keys-only        stop after FLUX.2 has dressed the key frames
    python outfit_video_run.py --list                             the catalogue's ids

Each run costs GPU time (about $0.6-0.8 with --size 14b-fast --steps 6; the cost line after the run estimates
it, the Modal balance is the real number): run only when it is wanted.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "app" / "src" / "main" / "assets"
KINDS = {"upper_body": "top", "lower_body": "bottom"}


def catalogue() -> dict:
    """id -> (kind, front picture, back picture or None, the catalogue's words or None)."""
    items = {}
    for folder in ("garments/real", "garments/photo"):
        path = ASSETS / folder / "catalog.json"
        if not path.exists():
            continue
        for g in json.loads(path.read_text(encoding="utf-8")).get("garments", []):
            kind = KINDS.get(g.get("category"))
            if kind and g.get("front"):
                back = g.get("back")
                items[g["id"]] = (kind, ASSETS / folder / g["front"], ASSETS / folder / back if back else None,
                                  g.get("describe") or None)
    shoes = ASSETS / "shoes" / "catalog.json"
    if shoes.exists():
        for s in json.loads(shoes.read_text(encoding="utf-8")).get("shoes", []):
            items[s["id"]] = ("shoe", ASSETS / "shoes" / s["picture"], None, s.get("describe") or None)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?")
    p.add_argument("--top")
    p.add_argument("--bottom")
    p.add_argument("--shoe")
    p.add_argument("--size", choices=["14b", "14b-fast", "1.3b"], default="14b",
                   help="14b-fast: the lightx2v speed add-on (use --steps 4-8)")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--no-refs", action="store_true", help="give VACE the dressed key frames only, not the garment pictures")
    p.add_argument("--no-back", action="store_true", help="dress a front key frame only, even if the person turns")
    p.add_argument("--keys-only", action="store_true", help="stop after FLUX.2 has dressed the key frames (they are kept for the next run)")
    p.add_argument("--fresh-keys", action="store_true", help="dress the key frames again even if this video and outfit were dressed before")
    p.add_argument("--out", help="the folder for the results (default: outfit_runs/<time> beside this script)")
    p.add_argument("--force", action="store_true", help="use the key frames even if FLUX.2 moved the person in them")
    p.add_argument("--mask", choices=["outline", "loose"], default="loose",
                   help="where VACE may draw: the old clothes' outline (first runs) or a loose shape that hides it")
    p.add_argument("--reuse-run", help="a run's name (info.json 'run'): reuse its frames and stored key frames "
                                       "instead of reading the video and dressing key frames again")
    p.add_argument("--finish-run", help="a run stopped after VACE (no out/info.json): finish it from its saved "
                                        "frames, key frames and VACE frames (only the put-back's L4s are paid)")
    p.add_argument("--tucked", choices=["no", "yes", "auto"], default="no",
                   help="how the new top is worn: out (no), tucked in (yes), or as the person wears theirs (auto: "
                        "asks the 48 GB reader, about 60-90 s and $0.1-0.15 more)")
    p.add_argument("--limit", type=int, help="seconds after which the job is stopped and its machines let go "
                                             "(default: 600 with --size 14b-fast, else 2400)")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    items = catalogue()
    if a.list:
        for gid, (kind, front, back, words) in sorted(items.items(), key=lambda x: (x[1][0], x[0])):
            print(f"{kind:7s} {gid:24s} {'front+back' if back else 'front':10s} {(words or '(described by the engine)')[:70]}")
        return
    if not a.video or not (a.top or a.bottom or a.shoe):
        p.error("give a video and at least one of --top, --bottom, --shoe")
    garments = {}
    for kind, gid in (("top", a.top), ("bottom", a.bottom), ("shoe", a.shoe)):
        if not gid:
            continue
        if gid not in items or items[gid][0] != kind:
            p.error(f"{gid!r} is not a {kind} in the catalogue (see --list)")
        _, front, back, words = items[gid]
        # The catalogue's pictures are cut out when they are added, so the engine does not cut them again (the
        # phone sends them with ?cut=1).
        garments[kind] = {"front": front.read_bytes(), "back": back.read_bytes() if back else None, "cut": True,
                          "words": words, "id": gid}
    video = Path(a.video).read_bytes()
    settings = {"size": a.size, "steps": a.steps, "refs": not a.no_refs, "back": not a.no_back,
                "keys_only": a.keys_only, "fresh_keys": a.fresh_keys, "force": a.force, "mask": a.mask,
                "reuse_run": a.finish_run or a.reuse_run, "finish": bool(a.finish_run), "tucked": a.tucked}
    limit = a.limit or (600 if a.size == "14b-fast" else 2400)   # 480 stopped a new outfit + back view at 8 min
    out = Path(a.out) if a.out else HERE / "outfit_runs" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    print(f"dressing {a.video} in {', '.join(g['id'] for g in garments.values())}; settings {settings}")
    print(f"results go to {out}; stopped after {limit} s at most")

    import modal
    sys.path.insert(0, str(HERE))
    from outfit_video_engine import app, dress_video
    t0 = time.time()
    with modal.enable_output(), app.run():
        call = dress_video.spawn(video, garments, settings)
        try:
            result = call.get(timeout=limit)
        except (TimeoutError, modal.exception.TimeoutError):   # Modal's own is not Python's
            call.cancel()                      # leaving app.run() then stops every machine of this app
            print(f"STOPPED: the job ran past {limit} s. Nothing came back; if VACE had finished, its frames are "
                  f"kept: --finish-run <the run's name, printed above> finishes it.")
            sys.exit(2)
    for name, data in result["files"].items():
        (out / name).write_bytes(data)
    print(f"done in {time.time() - t0:.0f} s: {', '.join(sorted(result['files']))}")
    print(json.dumps({k: result["info"].get(k) for k in ("keys", "facts", "key_frame_match", "stopped", "tucked", "mask",
                                                         "frames_from", "seconds", "machines", "vace", "cost")}, indent=2))
    cost = result["info"].get("cost") or {}
    print(f"cost estimate: about ${cost.get('dollars')} (check the Modal balance: that is the real number)")


if __name__ == "__main__":
    main()
