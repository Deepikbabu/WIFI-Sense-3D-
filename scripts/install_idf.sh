#!/bin/bash
# Installs ESP-IDF v5.5.7 (version tested by esp-csi CI) for the esp32 target.
set -e
# Network drops the post-quantum TLS hello to pypi.org; see scripts/openssl_classic.cnf
export OPENSSL_CONF=~/wifisense/scripts/openssl_classic.cnf
cd ~/wifisense/firmware
LOG=~/wifisense/docs/idf_install.log
{
  date
  [ -d esp-idf ] || git clone -b v5.5.7 --depth 1 --recursive --shallow-submodules https://github.com/espressif/esp-idf.git
  cd esp-idf
  git describe --tags
  ./install.sh esp32
  date
  echo IDF_INSTALL_DONE
} > "$LOG" 2>&1 || echo IDF_INSTALL_FAILED >> "$LOG"
