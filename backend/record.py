#!/usr/bin/env python3
"""Record one labelled CSI session from the ESP32 to data/raw/.

Example:
    venv/bin/python backend/record.py walking --person deepika --duration 60

Writes:
    data/raw/walking_session03.csv       host_time + the CSI line exactly as received
    data/raw/walking_session03.json      metadata (date, channel, person, layout, counts, events)

Raw lines are stored unchanged; filtering happens later (data/processed/).
For guided recording of a whole dataset, use scripts/record_guide.py instead.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import serial

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csi_parser import META_FIELDS, parse_line  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ACTIVITIES = ["empty", "standing", "sitting", "walking", "fall"]
HEADER = "host_time," + ",".join(META_FIELDS) + ",data\n"


def next_session_path(activity: str, raw_dir: Path) -> Path:
    """Next free <activity>_sessionNN.csv (also counts rejected sessions, so names are never reused)."""
    nums = [int(m.group(1)) for p in list(raw_dir.glob(f"{activity}_session*.csv"))
            + list((raw_dir / "rejected").glob(f"{activity}_session*.csv"))
            if (m := re.fullmatch(rf"{activity}_session(\d+)\.csv", p.name))]
    return raw_dir / f"{activity}_session{max(nums, default=0) + 1:02d}.csv"


def read_lines(ser):
    """Yield complete lines from a serial port, reading in chunks.

    pyserial's readline() reads one byte per system call, which is too slow for
    ~100 CSI lines/s of ~500 bytes each on a Pi.
    """
    buf = b""
    while True:
        chunk = ser.read(max(1, ser.in_waiting))
        if not chunk:
            yield None  # timeout, lets the caller check the clock
            continue
        buf += chunk
        *lines, buf = buf.split(b"\n")
        yield from lines


def record_session(activity: str, duration: float, port: str = "/dev/ttyUSB0", baud: int = 921600,
                   out_dir: Path = RAW_DIR, meta_extra: dict | None = None, events: list | None = None,
                   on_tick=None, quiet: bool = False) -> dict:
    """Record one session. Returns the metadata dict (also written next to the CSV).

    events:  a list that other threads may append {"t": host_time, "label": ..., "source": ...}
             to while recording (e.g. the moment of a fall); saved in the metadata.
    on_tick: optional callback(elapsed_s, packets, corrupted, rate, last_rssi) about every 0.25 s.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = next_session_path(activity, out_dir)
    events = events if events is not None else []
    meta = {
        "activity": activity.upper(),
        "session_file": csv_path.name,
        "start": datetime.now().astimezone().isoformat(timespec="seconds"),
        "port": port,
        "baud": baud,
        "simulated": False,
        **(meta_extra or {}),
    }
    good = bad = 0
    channels: set[int] = set()
    rssi = None
    with serial.serial_for_url(port, baud, timeout=0.25) as ser, open(csv_path, "w", newline="") as out:
        ser.reset_input_buffer()
        out.write(HEADER)
        t_start = t_tick = time.time()
        meta["start_time"] = t_start
        try:
            for raw in read_lines(ser):
                now = time.time()
                if now - t_start >= duration:
                    break
                if raw:
                    line = raw.decode("ascii", errors="replace").rstrip("\r\n")
                    pkt = parse_line(line)
                    if pkt is None:
                        if line.startswith("CSI_DATA"):
                            bad += 1
                    else:
                        out.write(f"{now:.6f},{line}\n")
                        good += 1
                        channels.add(pkt.meta["channel"])
                        rssi = pkt.meta["rssi"]
                if now - t_tick >= 0.25:
                    t_tick = now
                    rate = good / max(now - t_start, 1e-6)
                    if on_tick:
                        on_tick(now - t_start, good, bad, rate, rssi)
                    elif not quiet:
                        print(f"  {now - t_start:5.1f}s  packets={good}  rate={rate:5.1f}/s  "
                              f"corrupted={bad}  rssi={rssi}", end="\r")
        except KeyboardInterrupt:
            meta["stopped_early"] = True
    elapsed = time.time() - t_start
    meta.update({
        "end": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duration_s": round(elapsed, 2),
        "packets": good,
        "corrupted_lines": bad,
        "packets_per_s": round(good / elapsed, 1) if elapsed else 0,
        "channels_seen": sorted(channels),
        "events": [dict(e, t_rel=round(e["t"] - t_start, 3)) for e in list(events)],
    })
    csv_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    meta["csv_path"] = str(csv_path)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("activity", choices=ACTIVITIES)
    ap.add_argument("--duration", type=float, default=60, help="seconds (default 60)")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--person", default="unknown")
    ap.add_argument("--receiver-id", default="esp32_rx_01")
    ap.add_argument("--channel", type=int, default=None, help="router 2.4 GHz channel")
    ap.add_argument("--layout", default="", help="short room layout description")
    ap.add_argument("--notes", default="")
    ap.add_argument("--countdown", type=int, default=3, help="seconds before recording starts")
    ap.add_argument("--out-dir", default=str(RAW_DIR))
    args = ap.parse_args()

    for s in range(args.countdown, 0, -1):
        print(f"Starting in {s}... get into position for {args.activity.upper()}", end="\r")
        time.sleep(1)
    print(f"\nRecording {args.activity.upper()} for {args.duration}s (Ctrl+C to stop early)")
    meta = record_session(
        args.activity, args.duration, args.port, args.baud, Path(args.out_dir),
        meta_extra={"person": args.person, "receiver_id": args.receiver_id, "wifi_channel": args.channel,
                    "room_layout": args.layout, "notes": args.notes})
    print(f"\nSaved {meta['csv_path']} ({meta['packets']} packets, {meta['packets_per_s']}/s, "
          f"{meta['corrupted_lines']} corrupted)")
    if meta["packets"] == 0:
        print("WARNING: no CSI packets received. Is the ESP32 flashed and connected to the router?")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
