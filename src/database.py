from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .utils import DB_PATH, ensure_dirs, relative


class VehicleDB:
    def __init__(self, path: Path = DB_PATH):
        ensure_dirs()
        self.path = path
        self.create()

    def connect(self):
        return sqlite3.connect(self.path)

    def create(self):
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicle_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vehicle_number TEXT NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT,
                    source_type TEXT NOT NULL,
                    image_path TEXT,
                    confidence_score REAL,
                    status TEXT NOT NULL,
                    gate_name TEXT DEFAULT 'Main Gate'
                )
                """
            )
            columns = [row[1] for row in conn.execute("PRAGMA table_info(vehicle_logs)").fetchall()]
            if "gate_name" not in columns:
                conn.execute("ALTER TABLE vehicle_logs ADD COLUMN gate_name TEXT DEFAULT 'Main Gate'")

    def record(self, vehicle_number, source_type, image_path=None, confidence=0.0, cooldown=60, gate_name="Main Gate"):
        now = datetime.now()
        vehicle_number = vehicle_number.strip().upper()
        with self.connect() as conn:
            active = conn.execute(
                "SELECT id, entry_time FROM vehicle_logs WHERE vehicle_number=? AND status='inside' ORDER BY id DESC LIMIT 1",
                (vehicle_number,),
            ).fetchone()
            if active:
                entry_time = datetime.fromisoformat(active[1])
                if now - entry_time < timedelta(seconds=cooldown):
                    return "duplicate"
                conn.execute(
                    "UPDATE vehicle_logs SET exit_time=?, status='exited', gate_name=? WHERE id=?",
                    (now.isoformat(timespec="seconds"), gate_name, active[0]),
                )
                return "exit"
            conn.execute(
                """
                INSERT INTO vehicle_logs
                (vehicle_number, entry_time, exit_time, source_type, image_path, confidence_score, status, gate_name)
                VALUES (?, ?, NULL, ?, ?, ?, 'inside', ?)
                """,
                (vehicle_number, now.isoformat(timespec="seconds"), source_type, relative(image_path), confidence, gate_name),
            )
            return "entry"

    def logs(self, search="", source="All", status="All", start_date=None, end_date=None):
        query = "SELECT * FROM vehicle_logs"
        where = []
        params = []
        if search:
            where.append("vehicle_number LIKE ?")
            params.append(f"%{search.upper()}%")
        if source != "All":
            where.append("source_type = ?")
            params.append(source)
        if status != "All":
            where.append("status = ?")
            params.append(status)
        if start_date:
            where.append("date(entry_time) >= date(?)")
            params.append(str(start_date))
        if end_date:
            where.append("date(entry_time) <= date(?)")
            params.append(str(end_date))
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY id DESC"
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def summary(self):
        with self.connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM vehicle_logs").fetchone()[0]
            inside = conn.execute("SELECT COUNT(*) FROM vehicle_logs WHERE status='inside'").fetchone()[0]
            exited = conn.execute("SELECT COUNT(*) FROM vehicle_logs WHERE status='exited'").fetchone()[0]
            today = conn.execute("SELECT COUNT(*) FROM vehicle_logs WHERE date(entry_time)=date('now','localtime')").fetchone()[0]
        return {"total": total, "inside": inside, "exited": exited, "today": today}
