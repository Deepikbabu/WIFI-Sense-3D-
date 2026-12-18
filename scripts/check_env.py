#!/usr/bin/env python3
"""Stage 1 environment check for Wi-FiSense 3D. Run with: venv/bin/python scripts/check_env.py"""
import grp
import importlib
import os
import pwd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
results = []


def check(name, ok, detail="", level=None):
    tag = level or ("PASS" if ok else "FAIL")
    results.append(tag)
    print(f"[{tag}] {name}" + (f"  ({detail})" if detail else ""))


print(f"Python {sys.version.split()[0]} at {sys.executable}")
check("running inside wifisense venv", sys.prefix == str(ROOT / "venv"), sys.prefix)

print("\n-- Python libraries")
for mod in ["serial", "numpy", "scipy", "pandas", "sklearn", "matplotlib",
            "joblib", "fastapi", "uvicorn", "websockets", "esptool"]:
    try:
        m = importlib.import_module(mod)
        check(mod, True, getattr(m, "__version__", "") or getattr(m, "VERSION", ""))
    except Exception as e:
        check(mod, False, str(e))

print("\n-- Serial access")
user = pwd.getpwuid(os.getuid()).pw_name
in_db = user in grp.getgrnam("dialout").gr_mem
active = grp.getgrnam("dialout").gr_gid in os.getgroups()
check("user in dialout group", in_db,
      "active in this session" if active else "reboot/log out to activate")

print("\n-- Firmware")
fw = ROOT / "firmware"
check("firmware/esp-csi", (fw / "esp-csi").is_dir())
check("csi_recv_router example",
      (fw / "esp-csi/examples/get-started/csi_recv_router/main/app_main.c").is_file())
check("ESP32-CSI-Tool (reference)", (fw / "ESP32-CSI-Tool").is_dir())
check("ESP-IDF export.sh", (fw / "esp-idf/export.sh").is_file())
tools = Path.home() / ".espressif/tools/xtensa-esp-elf"
check("ESP32 toolchain installed", tools.is_dir(), str(tools))

print("\n-- Data folders")
for d in ["data/raw", "data/processed", "data/public", "models", "backend",
          "ml", "dashboard", "scripts", "docs"]:
    check(d, (ROOT / d).is_dir())

print("\n-- Hardware (info only)")
dev = Path("/dev/ttyUSB0")
check("/dev/ttyUSB0", dev.exists(),
      "ESP32 found" if dev.exists() else "not connected yet, that's fine", level="INFO")

fails = results.count("FAIL")
print(f"\n{results.count('PASS')} passed, {fails} failed")
sys.exit(1 if fails else 0)
