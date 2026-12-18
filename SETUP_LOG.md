# Setup Log: Wi-FiSense 3D

## Stage 1: Environment setup (2026-12-18), COMPLETE

Verification: `venv/bin/python scripts/check_env.py` gives **27 passed, 0 failed**.

### System
| Item | Value |
|---|---|
| Board | Raspberry Pi 4B, 7.6 GB RAM, 4 cores |
| OS | Debian GNU/Linux 13 (trixie), aarch64, kernel 6.18.65+rpt-rpi-v8 |
| Disk | 57 GB SD card; 45 GB free before setup, about 2.5 GB used by setup |
| Python | 3.13.5 (system), venv at `~/wifisense/venv` |

### System packages (apt)
Everything from the brief was **already installed**, so no apt commands were run:
git 2.47.3, wget, curl, htop, screen 4.9.1, build-essential (gcc 14.2.0), python3-pip,
python3-venv, cmake 3.31.6, ninja 1.12.1, ccache, flex, bison, gperf, libffi-dev,
libssl-dev, dfu-util, libusb-1.0-0. VS Code (`code`) 1.151.0 and Thonny were also already there.
- `tmux` is **not** installed. `screen` is used instead.
- The user `pi` was already in the `dialout` group, and it is active, so no reboot is needed for it.
- `sudo apt update && sudo apt full-upgrade` was **not** run: sudo needs a password and the
  agent cannot type it. Optional for the user (see to-dos).

### Python packages (venv)
Full list in `requirements.txt` (129 packages, including dependencies). Main ones:
pip 26.3.1, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2,
joblib 1.6.0, pyserial 3.5, fastapi 0.168.3, uvicorn[standard] 0.58.0, websockets 17.4,
esptool 5.7.0, jupyterlab 4.7.0. No TensorFlow or PyTorch.

### Firmware tools
| Item | Version / path |
|---|---|
| esp-csi | `firmware/esp-csi`, commit 8633d67 (2026-04-22) |
| Receive example | `firmware/esp-csi/examples/get-started/csi_recv_router` (path as expected; needs IDF >= 4.4.1) |
| ESP32-CSI-Tool (reference only) | `firmware/ESP32-CSI-Tool`, commit cce5b1a (2023-03-29) |
| ESP-IDF | **v5.5.7** in `firmware/esp-idf`, target esp32. Tools in `~/.espressif` (839 MB) |
| ESP32 compiler | xtensa-esp-elf gcc 14.4.0 (esp-14.4.0_20261030) |
| Shell alias | `get_idf` in `~/.bashrc` loads ESP-IDF (`. ~/wifisense/firmware/esp-idf/export.sh`) |

Why v5.5.7: the esp-csi README does not name a version. Its CI (`.gitlab-ci.yml`) builds
the examples with IDF release-v5.4 and release-v5.5, so the latest stable 5.5 release was chosen.
Installed using `scripts/install_idf.sh` inside `screen` (log: `docs/idf_install.log`).

### Public datasets
See `data/public/README.md`.
- Zenodo 8021099: downloaded, MD5 verified, extracted to `data/public/zenodo_esp32/`.
  It contains **preprocessed PNG images** (400x52 CSI windows) plus label CSVs, not raw CSI lines.
- Mendeley x4x5xttvwt: **manual download needed** (Cloudflare browser check blocks scripts).

### Git
`git init` done, branch `main`, `.gitignore` created. First commit f7400b1.
- Identity set **for this repo only** (not global): name `Deepika`, email
  `136628175+Deepikbabu@users.noreply.github.com` (GitHub private noreply address).
- Remote `origin` = https://github.com/Deepikbabu/WIFI-Sense-3D-.git
- Repo is **public**. User installed GitHub CLI (`gh`) and logged in as Deepikbabu.
  First push done on 2026-12-18 with `gh` as the credential helper for that one command only
  (`git -c credential.helper='!gh auth git-credential' push`); global git config unchanged.
`.gitignore` also excludes the cloned `firmware/esp-csi` and `firmware/ESP32-CSI-Tool` repos (re-clone them instead of committing them).

### Problems and fixes
1. **pip / pypi.org downloads timed out** (ESP-IDF's installer had the same problem).
   Cause: Debian 13's OpenSSL sends a large post-quantum TLS "hello" (X25519MLKEM768).
   On this network, that oversized first packet to pypi.org (Fastly) is dropped, so the
   connection hangs. GitHub and Zenodo work.
   Fix (no system change): `scripts/openssl_classic.cnf` restricts TLS to classic key exchange.
   Use it **only** when pip or the ESP-IDF installer needs PyPI:
   ```bash
   OPENSSL_CONF=~/wifisense/scripts/openssl_classic.cnf pip install <package>
   ```
2. Mendeley download returned an HTML "Just a moment..." page instead of the zip. The bad
   file was deleted, and the manual download steps are in `data/public/README.md`.

### Still to do by the user
1. Download the Mendeley dataset manually (steps in `data/public/README.md`).
2. Set the router's 2.4 GHz band to a fixed channel (e.g. 6), not Auto.
3. When the ESP32 arrives, connect it with a **data** USB cable and run `ls /dev/ttyUSB*`.
4. Optional: `sudo apt update && sudo apt full-upgrade -y` (needs your password).
5. Optional: `sudo apt install -y tmux`.

## Later additions (2026-12-18, Phases A-G)

| Item | Version | Why |
|---|---|---|
| pytest (venv) | 9.2.0 | unit tests in `tests/` |
| httpx (venv) | 0.29.0 | needed by FastAPI's TestClient |
| gpiozero (venv) | 2.0.1.post3 | fall buzzer |
| Three.js | r187 (0.187.0), in `dashboard/vendor/` | served from the Pi, not a CDN (checksums in `SHA256SUMS`) |
| ESP32 firmware | `firmware/csi_recv_router`, built with IDF v5.5.7 | esp_csi_gain_ctrl 0.1.5 downloaded by the IDF component manager |

Problems and fixes:
1. **lgpio did not install** (gpiozero's GPIO backend for the venv). It has to be compiled and needs
   `swig` and `liblgpio-dev`, which need sudo. The buzzer code falls back to doing nothing until then.
   To enable the buzzer later:
   ```bash
   sudo apt install -y swig liblgpio-dev
   OPENSSL_CONF=~/wifisense/scripts/openssl_classic.cnf ~/wifisense/venv/bin/pip install lgpio
   ```
2. **Three.js is served locally** because browsers on this network may hit the same dropped large-TLS-hello
   problem with CDNs that pip had with PyPI. Downloaded once with the OpenSSL workaround.
3. piwheels (extra index in `/etc/pip.conf`) sometimes drops connections. pip retries and it works.
