import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

DB = Path(__file__).resolve().parent.parent / "database" / "history.db"


def connect():
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS history (waktu TEXT, ear REAL, mar REAL,"
                " durasi_tertutup REAL, kedipan_per_menit REAL, hasil TEXT)")
    return con


def save(v, label):
    with closing(connect()) as con, con:
        con.execute("INSERT INTO history VALUES (?,?,?,?,?,?)", (
            datetime.now().isoformat(sep=" ", timespec="seconds"), v["EAR_mean"],
            v["MAR_mean"], v["eye_closed_duration_sec"], v["blink_rate_per_min"], label))


def load():
    with closing(connect()) as con:
        return pd.read_sql("SELECT * FROM history ORDER BY waktu DESC", con)


def clear():
    with closing(connect()) as con, con:
        con.execute("DELETE FROM history")
