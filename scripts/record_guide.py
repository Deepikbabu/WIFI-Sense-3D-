#!/usr/bin/env python3
"""Guided recording of the Wi-FiSense training dataset (Phase J).

    venv/bin/python scripts/record_guide.py            # interactive, follow the prompts
    venv/bin/python scripts/record_guide.py --status   # just show progress

It keeps track of how many sessions each activity has, suggests what to record next
(interleaving activities so no class is recorded only at one time of day), tells the
person what to do, counts down, records, and checks each session's quality.

FALL sessions are short (12 s): the person stands, and at "GO" falls onto a mattress, then
lies still. Press Enter (or the optional GPIO button) at the moment of the fall to mark it;
training uses that mark to label only the windows around the fall.

SAFETY: only staged, controlled falls onto a thick mattress or crash mat. Stop if anything hurts.
"""
from __future__ import annotations

import argparse
import json
import select
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from record import RAW_DIR, record_session  # noqa: E402

PLAN = {
    "empty":    {"sessions": 5, "duration": 60},
    "standing": {"sessions": 5, "duration": 60},
    "sitting":  {"sessions": 5, "duration": 60},
    "walking":  {"sessions": 5, "duration": 60},
    "fall":     {"sessions": 15, "duration": 12, "cue_at": 4},
}
INSTRUCTIONS = {
    "empty": "Leave the room (or stand far outside the router-ESP32 area) and close the door. "
             "Nobody moves in the area until the beep.",
    "standing": "Stand in the activity area between router and ESP32. Stay mostly still: "
                "natural small movements are fine, no walking.",
    "sitting": "Sit on the chair in the activity area. Sit naturally (you may use a phone or read). "
               "Do not get up until the beep.",
    "walking": "Walk around the activity area at a normal pace, in different directions, "
               "for the whole session.",
    "fall": "Stand on the mattress. At 'GO!' do a controlled fall onto the mattress and lie still "
            "until the end. Press ENTER (or the button) at the moment you hit the mattress. "
            "Only fall onto a thick mattress; stop if anything hurts.",
}
EXPECTED_RATE = 100.0
CONFIG = RAW_DIR / "guide_config.json"


# ---------------------------------------------------------------- progress
def progress(raw_dir: Path) -> dict:
    """Sessions and minutes recorded per activity (rejected sessions are not counted)."""
    out = {a: {"sessions": 0, "minutes": 0.0} for a in PLAN}
    for meta_path in sorted(raw_dir.glob("*_session*.json")):
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            continue
        a = meta.get("activity", "").lower()
        if a in out and not meta.get("simulated"):
            out[a]["sessions"] += 1
            out[a]["minutes"] += meta.get("duration_s", 0) / 60
    return out


def suggest_next(prog: dict) -> str | None:
    """Least complete activity (by fraction of planned sessions); None when the plan is done."""
    todo = [(prog[a]["sessions"] / PLAN[a]["sessions"], i, a) for i, a in enumerate(PLAN)
            if prog[a]["sessions"] < PLAN[a]["sessions"]]
    return min(todo)[2] if todo else None


def print_progress(prog: dict):
    print("\n  Activity    Sessions          Minutes")
    for a, p in prog.items():
        n, goal = p["sessions"], PLAN[a]["sessions"]
        bar = "#" * min(n, goal) + "-" * max(goal - n, 0)
        print(f"  {a:10s}  {n:2d}/{goal:<2d} [{bar:15s}]  {p['minutes']:5.1f}")


# ---------------------------------------------------------------- quality
def check_session(meta: dict, channel: int | None) -> list[str]:
    issues = []
    if meta["packets"] == 0:
        return ["no CSI packets at all: is the ESP32 flashed, powered and joined to the router?"]
    if meta["packets_per_s"] < 0.7 * EXPECTED_RATE:
        issues.append(f"low packet rate ({meta['packets_per_s']}/s, expected ~{EXPECTED_RATE:.0f}/s)")
    total = meta["packets"] + meta["corrupted_lines"]
    if meta["corrupted_lines"] > 0.02 * total:
        issues.append(f"{meta['corrupted_lines']} corrupted lines (>2%): try a lower baud or another cable")
    if len(meta["channels_seen"]) > 1:
        issues.append(f"Wi-Fi channel changed during the session: {meta['channels_seen']} (router on Auto?)")
    elif channel and meta["channels_seen"] and meta["channels_seen"][0] != channel:
        issues.append(f"channel {meta['channels_seen'][0]} differs from configured channel {channel}")
    if meta["activity"] == "FALL" and not any(e["label"] == "FALL" for e in meta["events"]):
        issues.append("no fall mark (Enter/button): the cue time will be used instead")
    if meta.get("stopped_early"):
        issues.append("stopped early")
    return issues


def reject(meta: dict, raw_dir: Path):
    rej = raw_dir / "rejected"
    rej.mkdir(exist_ok=True)
    csv = Path(meta["csv_path"])
    for p in (csv, csv.with_suffix(".json")):
        if p.exists():
            shutil.move(str(p), rej / p.name)


# ---------------------------------------------------------------- input helpers
class Marker:
    """Collects fall marks from the Enter key (and an optional GPIO button) while recording."""

    def __init__(self, events: list, button_pin: int | None, use_keyboard: bool):
        self.events, self.stop = events, threading.Event()
        self.button = None
        if button_pin is not None:
            try:
                from gpiozero import Button
                self.button = Button(button_pin)
                self.button.when_pressed = lambda: self._mark("button")
            except Exception as e:
                print(f"  (button on GPIO {button_pin} not available: {e})")
        self.thread = threading.Thread(target=self._keys, daemon=True) if use_keyboard else None
        if self.thread:
            self.thread.start()

    def _mark(self, source):
        self.events.append({"t": time.time(), "label": "FALL", "source": source})
        print("\a  >>> fall marked", flush=True)

    def _keys(self):
        while not self.stop.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                sys.stdin.readline()
                self._mark("key")

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        if self.button:
            self.button.close()


def ask(prompt: str, auto: bool, default: str = "") -> str:
    if auto:
        return default
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def load_config(args) -> dict:
    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    for k in ("person", "channel", "layout", "receiver_id", "port", "baud"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    if not args.auto:
        if "person" not in cfg:
            cfg["person"] = ask("Who is being recorded (name or id)? ", False) or "unknown"
        if not cfg.get("channel"):
            c = ask("Router 2.4 GHz channel (fixed, e.g. 6)? ", False)
            cfg["channel"] = int(c) if c.isdigit() else None
        if "layout" not in cfg:
            cfg["layout"] = ask("Short room layout note (e.g. 'bedroom, router desk, ESP32 shelf 4 m')? ", False)
    cfg.setdefault("receiver_id", "esp32_rx_01")
    cfg.setdefault("port", "/dev/ttyUSB0")
    cfg.setdefault("baud", 921600)
    return cfg


# ---------------------------------------------------------------- main loop
def run_one(activity: str, cfg: dict, args, raw_dir: Path) -> dict:
    plan = PLAN[activity]
    duration = plan["duration"] * args.duration_scale
    cue_at = plan.get("cue_at")
    cue_at = cue_at * args.duration_scale if cue_at else None
    print(f"\n=== {activity.upper()}  ({duration:.0f} s) ===\n  {INSTRUCTIONS[activity]}")
    if ask("  Press Enter when ready (s = skip): ", args.auto) == "s":
        return {}
    for s in range(args.countdown, 0, -1):
        print(f"  starting in {s}...\a", flush=True)
        time.sleep(1)
    print("  RECORDING")
    events: list = []
    marker = Marker(events, args.button_pin, use_keyboard=not args.auto) if activity == "fall" else None
    state = {"cued": False}

    def tick(elapsed, good, bad, rate, rssi):
        if cue_at and not state["cued"] and elapsed >= cue_at:
            state["cued"] = True
            events.append({"t": time.time(), "label": "FALL_CUE", "source": "cue"})
            print("\n\a  >>>>>>>>>>  GO!  FALL NOW  <<<<<<<<<<\n", flush=True)
        n = int(30 * min(elapsed / duration, 1))
        print(f"  [{'#' * n}{'-' * (30 - n)}] {elapsed:5.1f}/{duration:.0f}s  packets={good}  "
              f"{rate:5.1f}/s  rssi={rssi}   ", end="\r", flush=True)

    try:
        meta = record_session(activity, duration, cfg["port"], cfg["baud"], raw_dir,
                              meta_extra={"person": cfg["person"], "receiver_id": cfg["receiver_id"],
                                          "wifi_channel": cfg.get("channel"), "room_layout": cfg.get("layout", ""),
                                          "guided": True, "planned_duration_s": duration},
                              events=events, on_tick=tick)
    finally:
        if marker:
            marker.close()
    print(f"\a\n  done: {meta['packets']} packets, {meta['packets_per_s']}/s, "
          f"{meta['corrupted_lines']} corrupted  ->  {Path(meta['csv_path']).name}")
    issues = check_session(meta, cfg.get("channel"))
    if issues:
        print("  CHECK:\n   - " + "\n   - ".join(issues))
        serious = meta["packets"] == 0 or any("rate" in i or "channel" in i for i in issues)
        choice = ask("  Keep this session? [k]eep / [r]eject: ", args.auto, "r" if serious else "k")
        if choice.lower().startswith("r"):
            reject(meta, raw_dir)
            print("  moved to data/raw/rejected/")
            meta["rejected"] = True
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="show progress and exit")
    ap.add_argument("--person"); ap.add_argument("--channel", type=int); ap.add_argument("--layout")
    ap.add_argument("--receiver-id", dest="receiver_id"); ap.add_argument("--port")
    ap.add_argument("--baud", type=int)
    ap.add_argument("--button-pin", type=int, default=None, help="GPIO pin of an optional fall-mark button")
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--auto", type=int, default=0, help="(testing) record N suggested sessions without prompts")
    ap.add_argument("--duration-scale", type=float, default=1.0, help="(testing) scale all durations")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    global CONFIG
    CONFIG = raw_dir / "guide_config.json"

    if args.status:
        print_progress(progress(raw_dir))
        return 0
    cfg = load_config(args)
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"Person: {cfg['person']}   channel: {cfg.get('channel')}   port: {cfg['port']} @ {cfg['baud']}")
    done = 0
    while True:
        prog = progress(raw_dir)
        print_progress(prog)
        nxt = suggest_next(prog)
        if args.auto and done >= args.auto:
            return 0
        if nxt is None:
            print("\nThe recording plan is complete. Next: venv/bin/python ml/train_own.py")
            if args.auto:
                return 0
        choice = ask(f"\nEnter = record {nxt or '-'}, or type an activity ({', '.join(PLAN)}), q = quit: ",
                     args.auto, nxt or "q").lower()
        if choice in ("q", "quit") or (not choice and nxt is None):
            return 0
        activity = choice or nxt
        if activity not in PLAN:
            print(f"  unknown activity '{activity}'")
            continue
        run_one(activity, cfg, args, raw_dir)
        done += 1


if __name__ == "__main__":
    sys.exit(main())
