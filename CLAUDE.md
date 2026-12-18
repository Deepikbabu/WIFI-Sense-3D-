# Wi-FiSense 3D: Project Brief for the Agent

You are the build assistant for this project, running on the user's Raspberry Pi 4B.
Read this whole file before doing anything. It describes what we are building, the
rules to follow, and the task for the current stage.

---

## 1. What we are building

**Wi-FiSense 3D** is a camera-free human sensing system. It uses Wi-Fi
**Channel State Information (CSI)** to detect whether a person is in a room and what
they are doing, and shows the result on a live 3D web dashboard.

Core idea: Wi-Fi signals travel from the router to a receiver and bounce off walls,
furniture and people. When a person moves, sits or falls, the CSI (amplitude across
64 OFDM subcarriers) changes in a distinct pattern. An ESP32 measures CSI for every
packet, the Pi filters it and extracts features, a machine learning model classifies
the activity, and a Three.js dashboard displays it.

There are no cameras, no wearables and no LLMs in the sensing pipeline.

### Target capabilities
| Capability | Status |
|---|---|
| Presence detection (empty vs occupied) | Core |
| Activity classes: EMPTY, STANDING, SITTING, WALKING, FALL | Core |
| Movement intensity | Core |
| Live CSI heat map (subcarrier x time) | Core |
| Fall alert (buzzer on GPIO) | Core |
| Live 3D dashboard (room, signal particles, glowing figure in the detected pose) | Core |
| Room-zone position with 3-4 ESP32 nodes | Optional, later |
| Breathing detection, multi-person, drone deployment | Future scope only |

### Honest scope (always keep this true)
- The figure on the dashboard shows the **detected activity class** in a matching pose.
  It is **not** a measured body shape or skeleton. A single-antenna ESP32 cannot
  reconstruct body pose.
- With one receiver, the person's position on screen is illustrative, not measured.
- Never present simulated data as real sensor output. Label simulated data clearly.

---

## 2. Hardware

| Item | Details |
|---|---|
| Raspberry Pi 4B | Raspberry Pi OS 64-bit (aarch64). Processing server, ML, backend, hosts dashboard. |
| ESP-WROOM-32 (original ESP32, "ESP32 DevKit V1") | CSI receiver. 2.4 GHz only, 1 antenna. USB-to-serial chip CP2102 or CH340, appears as `/dev/ttyUSB0`. May not be connected yet. |
| Optional second ESP-WROOM-32 | Dedicated transmitter, if the user buys one. |
| Home Wi-Fi router | Signal source. The user will set 2.4 GHz to a **fixed channel** (e.g. 6). |
| USB data cable | ESP32 to Pi. |
| Optional | Push button (labelling), buzzer (fall alert) on Pi GPIO; Arduino Uno only as an output helper. |

### Topology
```
Router (fixed 2.4 GHz channel) ~~Wi-Fi~~> ESP32 (CSI receiver) --USB serial--> Pi 4B --WebSocket--> browser on phone/laptop
```
- ESP32 firmware: Espressif `esp-csi`, example `examples/get-started/csi_recv_router`
  (ESP32 joins the router, pings it ~100 times/s, prints CSI lines over serial).
- Serial baud: 921600 (fall back to 460800 or 500000 if a CH340 board drops data).
- Placement: router and ESP32 3-5 m apart at about 1 m height, activity area between them.

---

## 3. Software stack (all free)

| Layer | Tools |
|---|---|
| Firmware build/flash | ESP-IDF (version recommended by the esp-csi README), esptool |
| Acquisition | Python 3, pyserial |
| Signal processing | NumPy, SciPy (Butterworth low-pass, Hampel filter, FFT/STFT), pandas |
| ML | scikit-learn (Random Forest first, then SVM/KNN), joblib for saving models |
| Backend | FastAPI, uvicorn, websockets |
| Exploration | JupyterLab, matplotlib |
| Dashboard | Single HTML page with Three.js loaded from a CDN (nothing to install) |
| Version control | git, GitHub |

**Do not install TensorFlow or PyTorch on the Pi.** Deep learning (CNN/LSTM), if tried
later, is trained on Google Colab, and only the small model file is copied to the Pi.

---

## 4. Data flow and formats

Three separate streams; never mix them:
1. **Raw**: CSI lines exactly as received, saved to `data/raw/` before any filtering.
2. **Processed**: filtered amplitudes and extracted features, in `data/processed/`.
3. **Inference**: model outputs sent to the dashboard.

Recordings: one CSV per session, named `<activity>_session<NN>.csv`
(e.g. `walking_session03.csv`). Keep metadata: date, room layout, channel, person,
receiver id.

ML method: 1-2 s windows at ~100 packets/s; features such as variance, std, mean
amplitude, max-min range, FFT band energy per subcarrier group. **Split train/test by
session, never by random rows** (neighbouring CSI samples are highly correlated).

Message from the Pi to the dashboard (about 10 per second):
```json
{
  "timestamp": 1797420000,
  "receiver_id": "esp32_rx_01",
  "presence": true,
  "activity": "WALKING",
  "confidence": 0.87,
  "movement_intensity": 0.62,
  "packets_per_s": 100,
  "fall_alert": false
}
```

Public datasets for practising before our own data exists (ESP32-based):
- Mendeley "Radio Frequency-based Human Activity Dataset (ESP32, LOS/NLOS)":
  https://data.mendeley.com/datasets/x4x5xttvwt/1
- Zenodo "WiFi CSI-Based Long-Range Through-Wall HAR with the ESP32":
  https://zenodo.org/records/8021099
These are for building and testing the pipeline only. The final model must be trained
on recordings from the user's own room.

---

## 5. Project folder layout

Everything lives in `~/wifisense`:
```
~/wifisense/
├── CLAUDE.md            # this file
├── SETUP_LOG.md         # what was installed, versions, problems (agent maintains)
├── venv/                # Python virtual environment
├── firmware/
│   ├── esp-idf/
│   ├── esp-csi/
│   └── ESP32-CSI-Tool/  # reference only
├── backend/             # acquisition, parser, processing, features, inference, api
├── ml/                  # notebooks, training, evaluation
├── models/              # saved .pkl models
├── dashboard/           # Three.js page
├── data/
│   ├── raw/
│   ├── processed/
│   └── public/          # downloaded public datasets
├── scripts/             # helper scripts (env check, etc.)
└── docs/                # notes, photos, diagrams for the report
```

---

## 6. Roadmap

| Stage | Goal | Done when |
|---|---|---|
| **1. Environment setup (CURRENT)** | Install every tool, library and repo | Verification script passes |
| 2. CSI capture | Build and flash `csi_recv_router`, read live CSI on the Pi | CSI lines arrive on `/dev/ttyUSB0` and change when someone moves |
| 3. Signal processing | Parser, filters, live CSI heat map, empty vs movement comparison | Plots clearly differ between empty room and walking |
| 4. ML | Record labelled sessions, extract features, train Random Forest | Session-split accuracy and confusion matrix reported |
| 5. Backend | Live inference loop, FastAPI WebSocket, fall buzzer | JSON messages stream at ~10 Hz |
| 6. Dashboard | Three.js page driven by live messages | Dashboard reacts to real activity |
| 7. Extras (optional) | More nodes for zones, comparisons, report material | - |

---

## 7. Rules for the agent

1. Work only inside `~/wifisense` unless installing system packages.
2. Use the virtual environment `~/wifisense/venv` for all Python packages. Never
   `pip install` into the system Python and never use `--break-system-packages`.
3. Use `sudo` only for `apt` installs and adding the user to the `dialout` group.
   Ask the user before anything else that needs `sudo`, deletes files, or changes
   system configuration (network, boot, kernel, firmware of the Pi itself).
4. Do not flash the ESP32 or open serial ports in Stage 1.
5. Long installs (ESP-IDF): run them so they survive disconnects (e.g. inside
   `screen` or `tmux`) and tell the user roughly how long they take.
6. If a download fails (network, login wall), record it in `SETUP_LOG.md`, tell the
   user exactly what to download manually and where to put it, and continue.
7. Record every installed tool and version in `SETUP_LOG.md`.
8. Keep explanations short and practical; the user is a student building this as a
   project. Explain errors in plain language with the fix.
9. Never fabricate results, accuracies or sensor readings.

---

## 8. CURRENT TASK: Stage 1, install everything

See the original brief: system check, apt packages, VS Code, project folders and venv,
esp-csi + ESP32-CSI-Tool + ESP-IDF (version from esp-csi README, target esp32,
`get_idf` alias), public datasets into `data/public/`, git init + .gitignore (ask for
name/email before `git config --global`), `scripts/check_env.py`, then update
`SETUP_LOG.md`, give the manual to-dos (reboot for dialout, fixed router channel,
connect ESP32 with a data cable and run `ls /dev/ttyUSB*`), and stop.
Stage 2 starts only when the user says the ESP32 is connected.
