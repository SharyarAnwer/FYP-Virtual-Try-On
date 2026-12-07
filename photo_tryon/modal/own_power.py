"""Keeps an engine's GPUs awake while you work, and lets them sleep when you are done.

    python photo_tryon/modal/own_power.py wake               "Your own clothes": awake for 2 hours at most
    python photo_tryon/modal/own_power.py wake photo 4       Photo try-on, with 4 dressing GPUs (1 to 8)
    python photo_tryon/modal/own_power.py sleep [photo]      sleep now
    python photo_tryon/modal/own_power.py status [photo]     awake or not, and the minutes left

"wake" waits until the GPU has its model loaded. Photo try-on's machines each cost about $0.80 an hour while awake
(4 machines: about 5 cents a minute); after "sleep" they shut down once idle for about 2 minutes.

While awake, nothing waits for a GPU to start. It costs whether used or not, so after 2 hours it goes to sleep by
itself even if "sleep" is never run. Deploying the engine again also puts it to sleep.

The engines' addresses (with their key) are read from local.properties (ownClothesEngine=, photoTryOnEngine=);
they are never printed.
"""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


ENGINE = "ownClothesEngine"     # which engine's address: set from the command line ("photo" -> photoTryOnEngine)


def address() -> str:
    for line in (ROOT / "local.properties").read_text(encoding="utf-8").splitlines():
        if line.startswith(ENGINE + "="):
            return line.split("=", 1)[1].strip().rstrip("/")
    sys.exit(f"{ENGINE}= is not in local.properties")


def call(method: str, path: str, timeout: float = 60) -> dict:
    request = urllib.request.Request(address() + path, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"The engine answered {e.code}: {e.read()[:200].decode(errors='replace')}")
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f"The engine could not be reached: {e}")


def show(state: dict) -> None:
    if state["awake"]:
        machines = f" with {state['machines']} machines" if state.get("machines") else ""
        print(f"Awake{machines}: {state['minutes_left']} minutes left before it sleeps by itself.")
    else:
        print("Asleep: it wakes by itself on the next request (that first one then waits about 1 to 3 minutes).")


def main() -> None:
    global ENGINE
    args = sys.argv[1:]
    command = (args or [""])[0]
    machines = ""
    if len(args) > 1 and args[1] == "photo":
        ENGINE = "photoTryOnEngine"
        if len(args) > 2:
            machines = f"?machines={int(args[2])}"
    if command == "wake":
        show(call("POST", "/wake" + machines))
        print("Waiting for the GPU to load its model...")
        t0 = time.time()
        call("POST", "/ready", timeout=600)
        which = " photo" if ENGINE == "photoTryOnEngine" else ""
        print(f"Ready after {time.time() - t0:.0f} s. Run 'sleep{which}' when you are done.")
    elif command == "sleep":
        show(call("POST", "/sleep"))
    elif command == "status":
        show(call("GET", "/awake"))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
