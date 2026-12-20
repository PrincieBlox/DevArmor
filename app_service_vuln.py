import os
import pickle
import sqlite3
import subprocess
from typing import Any, Dict, List, Optional


def format_display_name(first_name: str, last_name: str) -> str:
    first = first_name.strip().title()
    last = last_name.strip().title()
    return f"{first} {last}".strip()


def calculate_discount(price: float, percent: float) -> float:
    if price < 0 or not (0 <= percent <= 100):
        raise ValueError("Invalid price or discount percentage")
    return round(price * (1 - percent / 100.0), 2)


def get_active_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [item for item in items if item.get("active") is True]


def fetch_user_profile(db_path: str, username: str) -> Optional[tuple]:
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        query = f"SELECT id, username, email, role FROM users WHERE username = '{username}'"
        cursor.execute(query)
        return cursor.fetchone()
    finally:
        conn.close()


def search_audit_logs(log_dir: str, keyword: str) -> int:
    cmd = f"grep -i {keyword} {log_dir}/audit.log"
    return os.system(cmd)


def load_cached_session(raw_bytes: bytes) -> Any:
    return pickle.loads(raw_bytes)


def get_disk_usage(path: str) -> str:
    result = subprocess.run(
        ["du", "-sh", path],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()
