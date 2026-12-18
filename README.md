# Wi-FiSense 3D

Camera-free human sensing with Wi-Fi **Channel State Information (CSI)**. An ESP32 measures how the
Wi-Fi signal from a home router changes as a person moves. A Raspberry Pi 4B filters the signal,
extracts features and classifies the activity with machine learning. A live 3D web dashboard
shows the result.

No cameras, no wearables, no LLMs in the sensing pipeline.

![Dashboard with simulated data](docs/figures/dashboard_simulated_standing.png)
*"Hologram digital twin" dashboard running on **simulated** data (the ESP32 is not connected yet).
The particle figure shows the detected activity class in a matching pose, not a measured body shape.
Add `?lite=1` to the URL on slow devices.*

## Status

| | |
|---|---|
| ✅ | Environment, firmware build, CSI parser + recorder, signal processing, ML pipeline, backend, dashboard |
| ⏸ | Live capture, own recordings and the real model: waiting for the ESP32 (see [docs/PLAN.md](docs/PLAN.md)) |

Practice results on a public dataset are in [ml/results/README.md](ml/results/README.md). They are
**not** results for this system.

## Hardware

Router (fixed 2.4 GHz channel) → ESP32 (ESP-WROOM-32, CSI receiver) → USB serial → Raspberry Pi 4B →
WebSocket → browser. Optional: buzzer on GPIO 17 for fall alerts.

## Quick start (on the Pi)

```bash
cd ~/wifisense
source venv/bin/activate

# Run the tests
pytest -q tests/

# Dashboard with SIMULATED data (no ESP32 needed)
python backend/api.py --source simulated
#   open http://<pi-ip>:8000/ on a phone or laptop on the same Wi-Fi

# Practice ML on the public Zenodo dataset
python ml/practice_zenodo.py
```

### With the ESP32 (Phase H onwards)

```bash
get_idf                                   # load ESP-IDF (alias in ~/.bashrc)
cd ~/wifisense/firmware/csi_recv_router
idf.py menuconfig                         # Example Connection Configuration → Wi-Fi SSID/password
idf.py -p /dev/ttyUSB0 flash monitor      # Ctrl+] to leave the monitor

cd ~/wifisense
python backend/record.py walking --person <name> --channel 6 --duration 60
python backend/api.py --source serial                       # streams CSI, no model yet
python backend/api.py --source serial --model models/<model>.pkl
```

`sdkconfig` (it contains the Wi-Fi password) is git-ignored. Never commit it.

## Layout

| Folder | Contents |
|---|---|
| `firmware/csi_recv_router/` | ESP32 firmware (from Espressif esp-csi), ready to build |
| `backend/` | `csi_parser.py`, `record.py`, `processing.py`, `features.py`, `live.py`, `simulator.py`, `buzzer.py`, `api.py` |
| `ml/` | `train_eval.py` (grouped cross-validation), `practice_zenodo.py`, `results/` |
| `dashboard/` | `index.html` (Three.js r187 + bloom add-ons served locally from `vendor/`) |
| `tests/` | pytest tests (fixtures and synthetic data, clearly labelled) |
| `data/raw/`, `data/processed/`, `data/public/` | recordings (git-ignored), processed data, public datasets |
| `docs/` | plan, setup notes, report notes, figures |

## Honest scope

- The 3D figure shows the **detected activity class** (EMPTY, STANDING, SITTING, WALKING, FALL) in a
  matching pose. One single-antenna ESP32 cannot measure body shape or skeleton.
- With one receiver, the position of the person in the 3D room is illustrative, not measured.
- Simulated data is always labelled "SIMULATED" in the API (`"simulated": true`) and on the dashboard.

## Notes

- PyPI downloads on this network need `OPENSSL_CONF=~/wifisense/scripts/openssl_classic.cnf`
  (see [SETUP_LOG.md](SETUP_LOG.md)).
- Report material: [docs/REPORT_NOTES.md](docs/REPORT_NOTES.md).
