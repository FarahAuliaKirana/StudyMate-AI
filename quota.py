"""
Batas pemakaian API key milik server.

Batas per sesi bisa diakali dengan memuat ulang halaman, jadi yang benar-benar
menjaga kuota adalah batas harian. Hitungannya di memori: berlaku untuk satu
instance, dan mulai dari nol lagi kalau instance berhenti.
"""

import os
import threading
from datetime import datetime, timedelta, timezone

WIB = timezone(timedelta(hours=7))
PER_SESSION = int(os.environ.get("MAX_QUESTIONS_PER_SESSION", "10"))
PER_DAY = int(os.environ.get("MAX_QUESTIONS_PER_DAY", "150"))


class DailyQuota:
    def __init__(self, limit: int = PER_DAY, today=lambda: datetime.now(WIB).date()):
        self.limit, self._today = limit, today
        self._day, self._used = None, 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._used = day, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True


DAILY = DailyQuota()
