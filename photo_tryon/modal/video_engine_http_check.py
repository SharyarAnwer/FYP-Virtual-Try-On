"""Puts one video (10 s or less) through the deployed video engine with plain web requests, exactly as the app
does: send the video and start preparing it, wait while "choosing clothes", then ask for the outfit.
Unlike video_engine_check.py it needs no Modal client on this computer (no cutting), only the address.

usage: python video_engine_http_check.py <video.mp4> <output folder> [top id] [bottom id] [seconds choosing]
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
video, out = Path(sys.argv[1]), Path(sys.argv[2])
top = sys.argv[3] if len(sys.argv) > 3 else "polo_pink"
bottom = sys.argv[4] if len(sys.argv) > 4 else "khaki_chinos"
choose = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
base = subprocess.run([sys.executable, str(here / "engine_key.py"), "video"], capture_output=True, text=True,
                      cwd=here).stdout.strip().splitlines()[-1]
assets = here.parents[1] / "app/src/main/assets/garments/real"
names = {g["id"]: g["name"] for g in json.loads((assets / "catalog.json").read_text())["garments"]}
out.mkdir(parents=True, exist_ok=True)


def call(method, path, data=None, kind="application/octet-stream"):
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": kind})
    with urllib.request.urlopen(req, timeout=600) as r:
        raw = r.read()
        return json.loads(raw) if r.headers.get("Content-Type", "").startswith("application/json") else raw


t0 = time.time()
print("health:", call("GET", "/health"), f"({time.time() - t0:.0f} s)", flush=True)
session = f"http_check_{int(time.time())}"
call("PUT", f"/video/{session}", video.read_bytes())
print(f"video sent ({video.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s", flush=True)
call("POST", f"/prepare/{session}", b"", "application/json")
print(f"preparing started; choosing clothes for {choose:.0f} s ...", flush=True)
time.sleep(choose)
for g in (top, bottom):
    if g:
        call("PUT", f"/garment/{g}/front", (assets / f"{g}_front.png").read_bytes())
t1 = time.time()
body = {"session": session, "top": top or None, "bottom": bottom or None,
        "top_name": names.get(top), "bottom_name": names.get(bottom)}
job = call("POST", "/job", json.dumps(body).encode(), "application/json")["job"]
print("Dress pressed", flush=True)
last = None
while True:
    s = call("GET", f"/job/{job}")
    if s["stage"] != last:
        print(f"{time.time() - t1:5.0f} s after Dress  {s['stage']}", flush=True)
        last = s["stage"]
    if s["state"] in ("done", "error"):
        break
    time.sleep(3)
if s["state"] == "error":
    print("error:", s["error"])
    sys.exit(1)
for name in ("dressed.mp4", "original.mp4"):
    (out / name).write_bytes(call("GET", f"/job/{job}/file/{name}"))
print(f"done {time.time() - t1:.0f} s after Dress ({time.time() - t0:.0f} s in all); engine timings {s['seconds']}; "
      f"saved in {out}", flush=True)
