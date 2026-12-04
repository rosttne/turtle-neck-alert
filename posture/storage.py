"""SQLite 기록 저장소. 영상은 저장하지 않고 1초 단위 판정 결과만 남긴다."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS baselines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    mode TEXT NOT NULL,
    values_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    mode TEXT NOT NULL,
    ts REAL NOT NULL,
    status TEXT NOT NULL,
    score REAL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    mode TEXT NOT NULL,
    ts REAL NOT NULL,
    bad_sec REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_user_ts ON samples(user_id, ts);
CREATE INDEX IF NOT EXISTS idx_alerts_user_ts ON alerts(user_id, ts);
"""


def day_range(day: date) -> tuple[float, float]:
    start = datetime.combine(day, datetime.min.time())
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


class Storage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._db.commit()

    # --- 사용자 ---
    def get_or_create_user(self, name: str) -> int:
        name = name.strip()
        if not name:
            raise ValueError("사용자 이름을 입력해 주세요.")
        with self._lock:
            row = self._db.execute("SELECT id FROM users WHERE name=?", (name,)).fetchone()
            if row:
                return int(row[0])
            cur = self._db.execute("INSERT INTO users(name, created_at) VALUES(?, ?)", (name, time.time()))
            self._db.commit()
            return int(cur.lastrowid)

    def list_users(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._db.execute("SELECT name FROM users ORDER BY name")]

    def user_id(self, name: str) -> int | None:
        with self._lock:
            row = self._db.execute("SELECT id FROM users WHERE name=?", (name.strip(),)).fetchone()
        return int(row[0]) if row else None

    # --- 기준 자세 ---
    def save_baseline(self, user_id: int, mode: str, values: dict[str, float]) -> None:
        with self._lock:
            self._db.execute("UPDATE baselines SET active=0 WHERE user_id=? AND mode=?", (user_id, mode))
            self._db.execute(
                "INSERT INTO baselines(user_id, mode, values_json, created_at) VALUES(?, ?, ?, ?)",
                (user_id, mode, json.dumps(values), time.time()),
            )
            self._db.commit()

    def get_baseline(self, user_id: int, mode: str) -> dict[str, float] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT values_json FROM baselines WHERE user_id=? AND mode=? AND active=1 ORDER BY id DESC LIMIT 1",
                (user_id, mode),
            ).fetchone()
        return json.loads(row[0]) if row else None

    # --- 기록 ---
    def add_sample(self, user_id: int, mode: str, ts: float, status: str, score: float | None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO samples(user_id, mode, ts, status, score) VALUES(?, ?, ?, ?, ?)",
                (user_id, mode, ts, status, score),
            )
            self._db.commit()

    def add_alert(self, user_id: int, mode: str, ts: float, bad_sec: float) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO alerts(user_id, mode, ts, bad_sec) VALUES(?, ?, ?, ?)", (user_id, mode, ts, bad_sec)
            )
            self._db.commit()

    def samples_on(self, user_id: int, day: date) -> list[tuple[float, str, float | None]]:
        lo, hi = day_range(day)
        with self._lock:
            return self._db.execute(
                "SELECT ts, status, score FROM samples WHERE user_id=? AND ts>=? AND ts<? ORDER BY ts",
                (user_id, lo, hi),
            ).fetchall()

    def alerts_on(self, user_id: int, day: date) -> list[tuple[float, float]]:
        lo, hi = day_range(day)
        with self._lock:
            return self._db.execute(
                "SELECT ts, bad_sec FROM alerts WHERE user_id=? AND ts>=? AND ts<? ORDER BY ts", (user_id, lo, hi)
            ).fetchall()

    def delete_user(self, name: str) -> dict[str, int] | None:
        """사용자와 그 사용자의 기준 자세·측정 기록·알림 기록을 모두 지운다.

        없는 사용자면 None, 지웠으면 표별로 지운 줄 수를 돌려준다.
        """
        with self._lock:
            row = self._db.execute("SELECT id FROM users WHERE name=?", (name.strip(),)).fetchone()
            if row is None:
                return None
            uid = int(row[0])
            counts = {}
            with self._db:  # 한 번에 모두 지우거나, 실패하면 하나도 지우지 않는다
                for table in ("alerts", "samples", "baselines"):
                    counts[table] = self._db.execute(f"DELETE FROM {table} WHERE user_id=?", (uid,)).rowcount
                self._db.execute("DELETE FROM users WHERE id=?", (uid,))
            return counts

    def close(self) -> None:
        with self._lock:
            self._db.close()
