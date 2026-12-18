# Public datasets

Only for building and testing the pipeline. The final model must be trained on our own room recordings.

| Folder | Source | Downloaded | Status |
|---|---|---|---|
| `zenodo_esp32/` | "WiFi CSI-Based Long-Range Through-Wall Human Activity Recognition with the ESP32", https://zenodo.org/records/8021099 (CC-BY-4.0) | 2026-12-18 | Done. 4 zips (DA_LOS, DA_NLOS, DP_LOS, DP_NLOS), MD5 checksums verified, extracted. |
| `mendeley_esp32/` | "Radio Frequency-based Human Activity Dataset (ESP32, LOS/NLOS)", https://data.mendeley.com/datasets/x4x5xttvwt/1 | - | **Manual download needed** (site sends a Cloudflare browser check). |

## Zenodo notes
- Contents are **preprocessed images**, not raw CSI lines: 1558 PNGs, 400 x 52, 8-bit grayscale
  (CSI amplitude window), plus `trainLabels.csv`, `validationLabels.csv`, `testLabels.csv`
  (`image_index,class`) and `meanStd.csv` in each folder.
- Good for practising the ML step; not usable for testing the serial parser.
- LOS = line of sight, NLOS = through-wall.

## Mendeley manual download
1. Open https://data.mendeley.com/datasets/x4x5xttvwt/1 in a browser.
2. Download "RF-based Human Activity Dataset ESP32 Microcontroller.zip" (about 113 MB).
3. Save it to `~/wifisense/data/public/mendeley_esp32/`.
4. Check it: `sha256sum` should give
   `dbd2aace6430691d8e2c811d47cc43ce8ce60c076081995b31e32361162c87f4`.
