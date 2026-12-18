"""Tests for the CSI parser and recorder.

The CSI lines here are TEST FIXTURES built in the documented esp-csi format,
not real sensor output.
"""
import json
import os
import subprocess
import sys
import threading
import time
import tty
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from csi_parser import (BUFFER_TO_SUBCARRIER, VALID_SUBCARRIERS, amplitude_matrix,  # noqa: E402
                        load_session, parse_line)


def make_line(pkt_id=0, values=None, first_word=0, rssi=-45, channel=6):
    """Build a fixture line exactly like app_main.c prints it for the ESP32."""
    if values is None:
        values = [(i % 20) - 10 for i in range(128)]
    meta = [pkt_id, "aa:bb:cc:dd:ee:ff", rssi, 11, 1, 7, 0, 0, 0, 0, 0, 0, 0, -95, 0,
            channel, 0, 123456 + pkt_id, 0, 52, 1, len(values), first_word]
    return "CSI_DATA," + ",".join(map(str, meta)) + ',"[' + ",".join(map(str, values)) + ']"'


def test_parse_basic():
    pkt = parse_line(make_line(pkt_id=5))
    assert pkt is not None
    assert pkt.meta["id"] == 5 and pkt.meta["rssi"] == -45 and pkt.meta["channel"] == 6
    assert pkt.meta["mac"] == "aa:bb:cc:dd:ee:ff"
    assert pkt.csi.shape == (64,)


def test_imag_real_order():
    vals = [0] * 128
    vals[2], vals[3] = 4, 3  # subcarrier buffer index 1: imag=4, real=3
    pkt = parse_line(make_line(values=vals))
    assert pkt.csi[1] == pytest.approx(3 + 4j)
    assert pkt.amplitude[1] == pytest.approx(5.0)


def test_first_word_invalid_zeroed():
    vals = [7] * 128
    pkt = parse_line(make_line(values=vals, first_word=1))
    assert pkt.csi[0] == 0 and pkt.csi[1] == 0 and pkt.csi[2] != 0


def test_subcarrier_ordering_and_valid_mask():
    vals = []
    for sc in BUFFER_TO_SUBCARRIER:  # encode the subcarrier index in the real part
        vals += [0, int(sc)]
    idx, csi = parse_line(make_line(values=vals)).ordered(valid_only=True)
    assert len(idx) == 52
    assert np.array_equal(idx, VALID_SUBCARRIERS)
    assert np.array_equal(csi.real.astype(int), VALID_SUBCARRIERS)
    idx_all, _ = parse_line(make_line(values=vals)).ordered(valid_only=False)
    assert np.array_equal(idx_all, np.arange(-32, 32))


@pytest.mark.parametrize("bad", [
    "",
    "I (1234) csi_recv_router: ================ CSI RECV ================",
    "type,id,mac,rssi,rate,...",
    make_line()[:200],                         # cut off mid-line
    make_line().replace(",11,", ",xx,", 1),    # garbage number
    make_line(values=list(range(100))),        # wrong length
])
def test_rejects_bad_lines(bad):
    assert parse_line(bad) is None


def test_amplitude_matrix_shape():
    pkts = [parse_line(make_line(i)) for i in range(10)]
    assert amplitude_matrix(pkts).shape == (10, 52)
    assert amplitude_matrix(pkts, valid_only=False).shape == (10, 64)


def test_recorder_over_fake_serial(tmp_path):
    """Run record.py against a pseudo-terminal that behaves like the ESP32 serial port."""
    master, slave = os.openpty()
    tty.setraw(slave)
    os.set_blocking(master, False)  # never let the feeder hang if nobody reads
    port = os.ttyname(slave)
    stop = threading.Event()

    def feed():
        i = 0
        while not stop.is_set():
            lines = [make_line(i)]
            if i % 50 == 3:
                lines.append(make_line(99)[:150])          # a corrupted line
                lines.append("I (99) wifi: some log line")  # a log line
            data = ("\n".join(lines) + "\n").encode()
            while data and not stop.is_set():  # write whole lines only, like real UART
                try:
                    data = data[os.write(master, data):]
                except BlockingIOError:
                    time.sleep(0.001)
                except OSError:
                    return
            i += 1
            time.sleep(0.01)

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    try:
        res = subprocess.run(
            [sys.executable, str(ROOT / "backend/record.py"), "walking", "--port", port,
             "--duration", "2", "--countdown", "0", "--person", "test", "--channel", "6",
             "--out-dir", str(tmp_path)],
            capture_output=True, text=True, timeout=30)
    finally:
        stop.set()
        t.join()
        os.close(master)
        os.close(slave)
    assert res.returncode == 0, res.stdout + res.stderr
    csv_path = tmp_path / "walking_session01.csv"
    meta = json.loads((tmp_path / "walking_session01.json").read_text())
    assert meta["activity"] == "WALKING" and meta["wifi_channel"] == 6
    assert meta["corrupted_lines"] >= 1
    times, pkts = load_session(csv_path)
    assert len(pkts) == meta["packets"] > 50
    assert np.all(np.diff(times) >= 0)
    # Raw lines must be stored exactly as received
    assert csv_path.read_text().splitlines()[1].split(",", 1)[1] == make_line(pkts[0].meta["id"])
