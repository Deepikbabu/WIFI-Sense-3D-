"""Fall alert buzzer on a Raspberry Pi GPIO pin.

Wiring (active buzzer module): signal -> GPIO 17 (physical pin 11), GND -> pin 9, VCC -> 3.3 V pin 1
(or 5 V for 5 V modules whose input accepts 3.3 V logic). A bare piezo needs a transistor driver.

If gpiozero cannot drive the pin (no lgpio backend installed, not a Pi, no buzzer),
the buzzer quietly does nothing and `available` is False. The rest of the system keeps working.
"""
from __future__ import annotations

import threading


class FallBuzzer:
    def __init__(self, pin: int = 17, enabled: bool = True, pin_factory=None):
        self.pin = pin
        self.device = None
        self.reason = "disabled"
        self.active = False
        self._lock = threading.Lock()
        if not enabled:
            return
        try:
            from gpiozero import Buzzer
            self.device = Buzzer(pin, pin_factory=pin_factory) if pin_factory else Buzzer(pin)
            self.reason = "ok"
        except Exception as e:
            self.reason = f"{type(e).__name__}: {e}"

    @property
    def available(self) -> bool:
        return self.device is not None

    def update(self, fall_alert: bool):
        """Call with every inference message; beeps while fall_alert is true."""
        with self._lock:
            if fall_alert == self.active:
                return
            self.active = fall_alert
            if not self.device:
                return
            if fall_alert:
                self.device.beep(on_time=0.2, off_time=0.2, background=True)
            else:
                self.device.off()

    def close(self):
        if self.device:
            self.device.off()
            self.device.close()
