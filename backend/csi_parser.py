"""Parse CSI lines printed by esp-csi `csi_recv_router` on the original ESP32.

Line format (one per packet, see firmware/csi_recv_router/main/app_main.c):

    CSI_DATA,<id>,<mac>,<rssi>,<rate>,<sig_mode>,<mcs>,<bandwidth>,<smoothing>,
    <not_sounding>,<aggregation>,<stbc>,<fec_coding>,<sgi>,<noise_floor>,<ampdu_cnt>,
    <channel>,<secondary_channel>,<local_timestamp>,<ant>,<sig_len>,<rx_format>,
    <len>,<first_word>,"[i0,r0,i1,r1,...]"

The data array holds `len` signed bytes: pairs of (imaginary, real) per subcarrier.
On the ESP32 with only L-LTF enabled, len = 128, i.e. 64 subcarriers stored in the order
0..31, -32..-1. Subcarrier 0 (DC) and the guard bands (+-27..+-32) carry no signal.
If first_word is 1, the first 4 bytes (subcarriers 0 and 1) are invalid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

META_FIELDS = [
    "type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth", "smoothing",
    "not_sounding", "aggregation", "stbc", "fec_coding", "sgi", "noise_floor", "ampdu_cnt",
    "channel", "secondary_channel", "local_timestamp", "ant", "sig_len", "rx_format",
    "len", "first_word",
]
INT_FIELDS = [f for f in META_FIELDS if f not in ("type", "mac")]

N_SUBCARRIERS = 64
# Buffer position -> subcarrier index for 64-subcarrier L-LTF: 0..31 then -32..-1
BUFFER_TO_SUBCARRIER = np.r_[np.arange(0, 32), np.arange(-32, 0)]
# Subcarriers that carry data/pilots in 20 MHz 802.11 (-26..-1 and 1..26): 52 in total
VALID_SUBCARRIERS = np.r_[np.arange(-26, 0), np.arange(1, 27)]


@dataclass
class CsiPacket:
    meta: dict
    csi: np.ndarray = field(repr=False)  # complex64, shape (64,), buffer order

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.csi)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.csi)

    def ordered(self, valid_only: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return (subcarrier_indices, csi) sorted from -32..31 (or the 52 valid ones)."""
        order = np.argsort(BUFFER_TO_SUBCARRIER)
        idx, values = BUFFER_TO_SUBCARRIER[order], self.csi[order]
        if valid_only:
            keep = np.isin(idx, VALID_SUBCARRIERS)
            idx, values = idx[keep], values[keep]
        return idx, values


def parse_line(line: str | bytes) -> CsiPacket | None:
    """Parse one serial line. Returns None for log lines, headers or corrupted lines."""
    if isinstance(line, bytes):
        line = line.decode("ascii", errors="replace")
    line = line.strip()
    if not line.startswith("CSI_DATA,"):
        return None
    head, sep, tail = line.partition(',"[')
    if not sep or not tail.endswith(']"'):
        return None  # cut off mid-line (serial dropout)
    parts = head.split(",")
    if len(parts) != len(META_FIELDS):
        return None
    meta: dict = dict(zip(META_FIELDS, parts))
    try:
        for f in INT_FIELDS:
            meta[f] = int(meta[f])
        raw = np.array(tail[:-2].split(","), dtype=np.int16)
    except ValueError:
        return None
    if len(raw) != meta["len"] or len(raw) % 2:
        return None
    if len(raw) != 2 * N_SUBCARRIERS:
        return None  # HT-LTF/STBC layouts are not used in this project
    imag, real = raw[0::2].astype(np.float32), raw[1::2].astype(np.float32)
    csi = (real + 1j * imag).astype(np.complex64)
    if meta["first_word"]:
        csi[:2] = 0  # first 4 bytes reported invalid by the driver
    return CsiPacket(meta=meta, csi=csi)


def load_session(path) -> tuple[np.ndarray, list[CsiPacket]]:
    """Load a data/raw session CSV written by record.py.

    Returns (host_times, packets). Each row is `host_time,<CSI line as received>`.
    """
    times, packets = [], []
    with open(path) as f:
        next(f, None)  # header
        for row in f:
            t, _, line = row.partition(",")
            pkt = parse_line(line)
            if pkt is not None:
                times.append(float(t))
                packets.append(pkt)
    return np.array(times), packets


def amplitude_matrix(packets: list[CsiPacket], valid_only: bool = True) -> np.ndarray:
    """Stack packets into an amplitude matrix of shape (n_packets, n_subcarriers)."""
    if not packets:
        return np.empty((0, len(VALID_SUBCARRIERS) if valid_only else N_SUBCARRIERS))
    return np.stack([np.abs(p.ordered(valid_only)[1]) for p in packets])
