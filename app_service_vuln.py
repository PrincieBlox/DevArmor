import os
import pickle
import sqlite3
from typing import Any, Optional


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
