# Wi-FiSense 3D: Work Plan in Phases

Status key: ⬜ not started · 🔄 in progress · ✅ done · ⏸ waiting for hardware

Rule for every phase: anything that runs on simulated or practice data is **labelled as such**.
Real accuracy and sensor results only come from Phase H onwards (own ESP32, own room).

---

## Part 1: Without the ESP32 (start now)

### Phase A: Firmware ready to flash  ✅
Goal: on the day the ESP32 arrives, only Wi-Fi details + flash remain.
- Copy `csi_recv_router` into `firmware/csi_recv_router/` (our own copy, tracked in git)
- Set target `esp32`, build it (no flashing), and let ESP-IDF download `esp_csi_gain_ctrl`
- Make sure `sdkconfig` (it will hold the Wi-Fi password) is never committed
- Done when: `idf.py build` succeeds and the `.bin` files exist
- Result: built 2026-12-18 in `firmware/csi_recv_router/` (IDF v5.5.7, esp_csi_gain_ctrl 0.1.5,
  921600 baud). Wi-Fi is still the placeholder `myssid`, so set it in menuconfig on arrival day.

### Phase B: Capture code  ✅
- `backend/csi_parser.py`: one CSI line → metadata + 64 complex values → amplitude/phase
- `backend/record.py`: serial → `data/raw/<activity>_session<NN>.csv` + metadata JSON
- Unit tests with sample lines written in the documented esp-csi format
- Done when: tests pass; recorder works against a fake serial stream
- Result: `tests/test_capture.py` passes. The recorder reads serial in chunks (pyserial's readline was
  too slow on the Pi).

### Phase C: Signal processing  ✅
- `backend/processing.py`: drop null/guard subcarriers, Hampel filter, Butterworth low-pass,
  sliding windows (1-2 s), movement intensity
- `backend/features.py`: per-window features (mean, std, variance, range, FFT band energy
  per subcarrier group)
- Tests on synthetic signals
- Done when: filters and features are tested; a demo plot shows "still" vs "moving" synthetic data
- Result: `tests/test_processing.py` passes; `docs/figures/synthetic_still_vs_moving.png` (synthetic).

### Phase D: ML pipeline (practice on Zenodo dataset)  ✅
- `ml/train_eval.py` (shared) + `ml/practice_zenodo.py`: Random Forest, then SVM/KNN, group-based (session) split,
  confusion matrix, saved with joblib
- Run on Zenodo data to prove the pipeline works (labelled "public dataset, not our room")
- Done when: pipeline runs end to end and produces a report + confusion matrix image
- Result: see `ml/results/README.md` (public data only, with caveats).

### Phase E: Backend server (simulated mode)  ✅
- `backend/api.py`: FastAPI + WebSocket, the JSON message from CLAUDE.md at ~10 Hz
- Source switch: `--source simulated` (adds `"simulated": true`) or `--source serial` (later)
- `backend/buzzer.py`: fall alert on GPIO (gpiozero), safe no-op when no buzzer
- Done when: a client receives ~10 messages/s
- Result: `tests/test_backend.py` passes (8-12 msg/s check; live source tested with fake serial + dummy
  model). Buzzer needs `lgpio` (sudo apt install swig liblgpio-dev), otherwise it is a safe no-op.

### Phase F: 3D dashboard  ✅
- `dashboard/index.html`: Three.js room, router + receiver, signal particles,
  figure in the detected pose (STANDING / SITTING / WALKING / FALL / empty),
  stats panel, CSI heat map, fall alert banner, big "SIMULATED DATA" badge when simulated
- Done when: dashboard follows the simulated stream on a phone/laptop browser
- Result: checked in headless Firefox at desktop and phone size, all poses + fall alert
  (screenshots in `docs/figures/dashboard_simulated_*.png`). Debug helpers: `?debug=1&act=SITTING`.

### Phase G: Report material  ✅
- System diagram, CSI basics, honest-scope section, setup photos placeholders
- Result: `docs/REPORT_NOTES.md` (TODO markers for real-data sections) and `README.md`.

---

## Part 2: With the ESP32 (after it arrives)

### Phase H: Live CSI (Stage 2)  ⏸
- Router on fixed channel; set SSID/password in menuconfig; flash; confirm `/dev/ttyUSB0`
- Done when: CSI lines arrive at ~100/s and change when someone moves

### Phase I: Own room analysis (Stage 3)  ⏸
- Live heat map; record empty vs walking; compare plots

### Phase J: Own dataset + model (Stage 4)  ⏸ (tools ready)
- Tools built in advance (tested on synthetic sessions only):
  `scripts/record_guide.py` (guided recording, quality checks, fall marks with Enter/button) and
  `ml/train_own.py` (session-held-out evaluation, calibration, saves `models/own_model.pkl`)
- Record labelled sessions for EMPTY, STANDING, SITTING, WALKING, FALL (several sessions each)
- Train and report session-split accuracy + confusion matrix (the real results for the report)

### Phase K: Live system (Stages 5-6)  ⏸
- Backend `--source serial` with the trained model; buzzer; dashboard on real data

### Phase L: Extras (Stage 7, optional)  ⏸
- More ESP32 nodes for zones, comparisons, final report
