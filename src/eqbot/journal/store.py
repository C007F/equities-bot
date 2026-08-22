"""Trade journal. Every decision, taken or refused, lands here.

Refusals are recorded alongside fills on purpose: the tuner needs to know how
often a threshold blocked something, otherwise it only ever sees the trades a
loose setting allowed and concludes that loose is better.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  id       INTEGER PRIMARY KEY AUTOINCREMENT,
  ts       TEXT NOT NULL,
  session  TEXT NOT NULL,
  kind     TEXT NOT NULL,
  symbol   TEXT,
  payload  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);

CREATE TABLE IF NOT EXISTS trades (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  session    TEXT NOT NULL,
  symbol     TEXT NOT NULL,
  strategy   TEXT NOT NULL,
  regime     TEXT NOT NULL,
  side       TEXT NOT NULL,
  qty        INTEGER NOT NULL,
  entry_ts   TEXT,
  entry_px   REAL,
  exit_ts    TEXT,
  exit_px    REAL,
  stop       REAL,
  pnl        REAL,
  costs      REAL,
  mae        REAL,          -- max adverse excursion, dollars
  mfe        REAL,          -- max favourable excursion, dollars
  params     TEXT,          -- the tunable set live at entry
  note       TEXT
);
CREATE INDEX IF NOT EXISTS idx_trades_session ON trades(session);
"""


class Journal:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as c:
            c.executescript(SCHEMA)
            c.commit()

    def log(self, kind: str, payload: dict[str, Any], *, session: str,
            symbol: str | None = None) -> None:
        with closing(sqlite3.connect(self.path)) as c:
            c.execute("INSERT INTO events (ts, session, kind, symbol, payload) "
                      "VALUES (?,?,?,?,?)",
                      (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       session, kind, symbol, json.dumps(payload, default=str)))
            c.commit()

    def open_trade(self, **kw: Any) -> int:
        cols = ", ".join(kw)
        marks = ", ".join("?" for _ in kw)
        with closing(sqlite3.connect(self.path)) as c:
            cur = c.execute(f"INSERT INTO trades ({cols}) VALUES ({marks})",
                            tuple(kw.values()))
            c.commit()
            return int(cur.lastrowid)

    def close_trade(self, trade_id: int, **kw: Any) -> None:
        sets = ", ".join(f"{k}=?" for k in kw)
        with closing(sqlite3.connect(self.path)) as c:
            c.execute(f"UPDATE trades SET {sets} WHERE id=?",
                      (*kw.values(), trade_id))
            c.commit()

    def recent_trades(self, limit: int = 200) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT * FROM trades WHERE exit_ts IS NOT NULL "
                             "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
