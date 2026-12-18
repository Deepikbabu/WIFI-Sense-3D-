# Wi-FiSense 3D: Report Notes

Draft material for the project report. Sections marked **TODO (Phase J)** need real measurements
from our own room. Do not fill them with simulated or public-dataset numbers.

---

## 1. Summary

Wi-FiSense 3D detects whether a person is in a room and what they are doing (empty, standing,
sitting, walking, fall) from changes in Wi-Fi Channel State Information (CSI), and shows the result
on a live 3D dashboard. It uses one ESP32 as the CSI receiver, the home router as the transmitter, and a
Raspberry Pi 4B for signal processing, machine learning and the web server. There are no cameras or
wearables, so it preserves privacy.

## 2. System architecture

```mermaid
flowchart LR
    R["Home router<br/>2.4 GHz, fixed channel"] -- "Wi-Fi packets<br/>(ping replies, ~100/s)" --> E["ESP32<br/>csi_recv_router firmware"]
    E -- "USB serial 921600 baud<br/>CSI_DATA lines" --> P1
    subgraph Pi["Raspberry Pi 4B"]
        P1["csi_parser.py<br/>64 subcarriers → 52 valid"] --> P2["processing.py<br/>resample 100 Hz · Hampel · 10 Hz low-pass"]
        P2 --> P3["features.py<br/>2 s windows → 49 features"]
        P3 --> P4["Model<br/>Random Forest / SVM / KNN"]
        P4 --> P5["api.py<br/>FastAPI WebSocket, 10 Hz"]
        P5 --> B["Buzzer<br/>GPIO 17 (fall alert)"]
        P1 -. "raw lines" .-> D[("data/raw/<br/>session CSVs")]
    end
    P5 -- "JSON over WebSocket" --> W["Browser dashboard<br/>Three.js 3D room + heat map"]
```

Plain-text version for slides:

```
Router ~~Wi-Fi~~> ESP32 --USB serial--> Pi: parse -> filter -> features -> model -> WebSocket --> Browser
                                         |                                  \-> GPIO buzzer
                                         \-> data/raw (recordings for training)
```

## 3. Background: what CSI is

- Wi-Fi (802.11n, 20 MHz) uses **OFDM**: the channel is split into **64 subcarriers** spaced
  312.5 kHz apart. 52 of them carry data or pilot tones. The rest are the DC carrier and guard bands at
  the edges, which carry no signal.
- Every packet starts with known training symbols (the L-LTF). The receiver compares what it
  received with what it expected, which gives one complex number per subcarrier. That number
  describes how the channel changed the signal: **CSI = amplitude + phase per subcarrier**.
- Indoors the signal arrives over many paths (direct, walls, furniture, people): **multipath**.
  A human body reflects and absorbs 2.4 GHz energy, so when a person moves, the mix of paths changes
  and the CSI amplitudes change in patterns that depend on the movement.
- We use **amplitude only**. On a single cheap receiver, the raw phase is dominated by clock and
  frequency offsets between router and ESP32 and needs calibration to be useful.

ESP32 specifics (from the esp-csi firmware and the ESP-IDF Wi-Fi CSI guide):
- With only L-LTF enabled, each packet gives 128 signed bytes = 64 subcarriers × (imaginary, real),
  stored in the order 0…31, −32…−1.
- We keep the 52 valid subcarriers (−26…−1, 1…26).
- `first_word_invalid = 1` marks the first 4 bytes (subcarriers 0 and 1) as invalid.

## 4. Hardware setup

| Item | Role |
|---|---|
| Home router, 2.4 GHz band on a **fixed** channel (not Auto) | Signal source. A changing channel would change the CSI pattern. |
| ESP-WROOM-32 DevKit V1 | Joins the router, pings the gateway ~100 times/s, prints CSI per reply |
| Raspberry Pi 4B (Debian 13, aarch64) | Processing, ML, backend, dashboard host |
| Optional buzzer (GPIO 17) | Fall alert |

Placement: router and ESP32 about 3–5 m apart, both about 1 m high, with the activity area in between.
**TODO (Phase H):** photo and floor sketch of the real room, the chosen channel, distances.

## 5. Software pipeline

1. **Firmware.** Espressif `esp-csi` example `csi_recv_router`, built with ESP-IDF v5.5.7 for the
   `esp32` target at 921600 baud.
2. **Acquisition** (`record.py`). Serial lines are stored **unchanged** in `data/raw/` with the
   Pi's receive time, one CSV per session (`walking_session03.csv`) plus a JSON metadata file (date,
   person, channel, receiver, layout, packet rate, corrupted-line count). Reading is done in chunks;
   reading one byte at a time could not keep up with 100 lines/s on the Pi.
3. **Parsing** (`csi_parser.py`). Validates every line (field count, length, numbers). Corrupted
   lines from serial dropouts are rejected, not repaired.
4. **Processing** (`processing.py`):
   - resampling to a uniform 100 Hz grid (packets arrive irregularly)
   - **Hampel filter** (window 11, 3σ, MAD-based) removes single-packet spikes
   - **Butterworth low-pass**, 4th order, 10 Hz cutoff. Human movement is below about 10 Hz.
     Zero-phase (`sosfiltfilt`) offline; causal with saved state for live use.
   - sliding windows of 2 s
5. **Features** (`features.py`). Subcarriers averaged into 4 groups (neighbours are highly
   correlated). Per group: mean, std, variance, range, skewness, kurtosis, mean absolute difference,
   and relative FFT energy in 0.1–0.5, 0.5–2, 2–5 and 5–10 Hz. Plus 5 whole-window features (mean and
   max std over subcarriers, mean coefficient of variation, mean correlation between subcarriers,
   first principal component share). 4 × (7 + 4) + 5 = 49 features in total.
6. **Models** (`ml/train_eval.py`). Random Forest (300 trees, balanced classes), SVM (RBF,
   standardised), KNN (k=7, standardised). Saved with joblib.
7. **Backend** (`backend/api.py`). FastAPI. Sends one inference message every 100 ms on `/ws`
   (format below) and CSI amplitude rows for the heat map on `/ws/csi`. The fall alert is latched for
   10 s and drives the buzzer.
8. **Dashboard** (`dashboard/index.html`). A "hologram digital twin" built with Three.js: a glass room
   with a blueprint floor, the router sending Wi-Fi as expanding light waves, a particle stream to the
   receiver that scatters around the person, and a figure made of about 2,800 light particles posed by the
   detected class. When the room is empty, the figure dissolves into dust. Bloom post-processing adds the
   glow. Panels show confidence and movement gauges, a 60 s activity history, a live CSI heat map, a
   fall banner, and a SIMULATED badge whenever the data is simulated. `?lite=1` turns off the glow for
   slow devices.

Message format (10 per second):
```json
{"timestamp": 1797420000, "receiver_id": "esp32_rx_01", "presence": true, "activity": "WALKING",
 "confidence": 0.87, "movement_intensity": 0.62, "packets_per_s": 100, "fall_alert": false,
 "simulated": false}
```

## 6. Evaluation method

- **Split by session, never by random rows.** Consecutive 2 s windows overlap and are nearly
  identical. With a random split the test set contains near-copies of training windows, and the
  accuracy says more about memorising than recognising. All windows from one recording session go
  either into training or into testing (`StratifiedGroupKFold`, groups = sessions).
- Report accuracy and macro-F1 (classes are not equally frequent), a confusion matrix, and the spread
  across folds.
- **TODO (Phase J):** number of sessions per class, people, days, and results.

### Practice run on a public dataset (pipeline check only)

On the Zenodo ESP32 dataset (Strohmayer & Kampel 2023), using blocks of consecutive windows as
groups, the pipeline reached 73–99% depending on the subset (details in `ml/results/README.md`).
Each class there is a single continuous recording, so the model can partly learn that recording
instead of the activity. Treat these numbers as an upper bound and as proof that the code runs,
**not** as the performance of Wi-FiSense 3D.

## 7. Results

**TODO (Phase J/K):**
- empty-room vs walking heat maps and motion scores (Phase I)
- session-split accuracy, macro-F1 and confusion matrix per model (Phase J)
- live system: end-to-end latency, packet rate, false fall alerts per hour (Phase K)

## 8. Honest scope and limitations

- **The figure is a class, not a body.** The dashboard poses a figure according to the detected
  class. A single-antenna ESP32 cannot reconstruct body pose or skeleton.
- **Position is illustrative.** With one receiver there is no measured location. Room-zone
  estimation would need 3–4 receivers (optional extension).
- **Environment-specific.** CSI patterns depend on the room, furniture, router position and
  channel. A model trained in one layout may fail after furniture is moved. Retraining or
  re-calibration is needed.
- **One person.** Multiple people overlap in the signal and are out of scope.
- **Falls are rare and staged.** Training falls are acted (onto a mattress for safety). Real falls
  differ, so fall detection is a demonstration, not a medical safety device.
- **Router traffic.** The packet rate depends on the router answering pings. Other network load can
  cause gaps, and the system reports packets/s so gaps are visible.

## 9. Figures available

| File | What | Data |
|---|---|---|
| `docs/figures/synthetic_still_vs_moving.png` | raw vs filtered heat map + motion score | **synthetic** |
| `docs/figures/dashboard_simulated_standing.png` | dashboard, desktop | **simulated** |
| `docs/figures/dashboard_simulated_fall.png` | dashboard fall alert | **simulated** |
| `docs/figures/dashboard_simulated_sitting.png`, `..._walking.png` | other poses | **simulated** |
| `docs/figures/dashboard_simulated_phone.png` | dashboard on a phone-sized screen | **simulated** |
| `ml/results/zenodo_*_confusion.png` | confusion matrices | **public dataset** |

Replace or add real-data figures in Phases I–K, and keep the data column honest in the report captions.

## 10. References

Check details (pages, years) against the original sources before submitting.

1. Espressif Systems. *esp-csi* (ESP32 CSI examples and tools). https://github.com/espressif/esp-csi
2. Espressif Systems. *ESP-IDF Programming Guide: Wi-Fi Channel State Information.*
   https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-guides/wifi.html#wi-fi-channel-state-information
3. J. Strohmayer and M. Kampel. "WiFi CSI-Based Long-Range Through-Wall Human Activity Recognition
   with the ESP32." *International Conference on Computer Vision Systems (ICVS)*, Springer, 2023,
   pp. 41–50. Dataset: https://zenodo.org/records/8021099
4. "Radio Frequency-based Human Activity Dataset (ESP32, LOS/NLOS)." Mendeley Data.
   https://data.mendeley.com/datasets/x4x5xttvwt/1 (add authors from the dataset page)
5. S. M. Hernandez and E. Bulut. "Lightweight and Standalone IoT Based WiFi Sensing for Active
   Repositioning and Mobility." *IEEE WoWMoM*, 2020. (ESP32 CSI Toolkit:
   https://github.com/StevenMHernandez/ESP32-CSI-Tool)
6. D. Halperin, W. Hu, A. Sheth and D. Wetherall. "Tool Release: Gathering 802.11n Traces with
   Channel State Information." *ACM SIGCOMM Computer Communication Review*, 41(1), 2011.
7. W. Wang, A. X. Liu, M. Shahzad, K. Ling and S. Lu. "Understanding and Modeling of WiFi Signal
   Based Human Activity Recognition." *ACM MobiCom*, 2015.
