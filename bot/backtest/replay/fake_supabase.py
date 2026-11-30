"""In-memory stand-in for the Supabase database.

The bot's own :class:`bot.logging.supabase_logger.SupabaseLogger` is used
unchanged; only the network client underneath it is swapped for this
one, which keeps the rows in Python dicts. Supports the handful of
PostgREST calls the logger makes (insert / select / update / upsert /
delete with eq, in_, gte, lte, is_, order, limit, single).
"""

from __future__ import annotations

import copy
import uuid
from datetime import datetime, timezone
from typing import Any

from bot.logging.supabase_logger import SupabaseLogger


class _Result:
    def __init__(self, data: Any) -> None:
        self.data = data


class _Query:
    def __init__(self, db: "FakeClient", table: str) -> None:
        self._db = db
        self._table = table
        self._op = "select"
        self._payload: Any = None
        self._filters: list[tuple[str, str, Any]] = []
        self._order: tuple[str, bool] | None = None
        self._limit: int | None = None
        self._single = False
        self._on_conflict: str | None = None

    # ---- operations ----
    def select(self, _cols: str = "*") -> "_Query":
        self._op = "select"
        return self

    def insert(self, payload: Any) -> "_Query":
        self._op, self._payload = "insert", payload
        return self

    def update(self, payload: dict[str, Any]) -> "_Query":
        self._op, self._payload = "update", payload
        return self

    def upsert(self, payload: Any, on_conflict: str | None = None) -> "_Query":
        self._op, self._payload, self._on_conflict = "upsert", payload, on_conflict
        return self

    def delete(self) -> "_Query":
        self._op = "delete"
        return self

    # ---- filters ----
    def eq(self, col: str, v: Any) -> "_Query":
        self._filters.append(("eq", col, v))
        return self

    def in_(self, col: str, vs: Any) -> "_Query":
        self._filters.append(("in", col, set(str(x) for x in vs)))
        return self

    def gte(self, col: str, v: Any) -> "_Query":
        self._filters.append(("gte", col, v))
        return self

    def lte(self, col: str, v: Any) -> "_Query":
        self._filters.append(("lte", col, v))
        return self

    def is_(self, col: str, v: Any) -> "_Query":
        self._filters.append(("is", col, v))
        return self

    def order(self, col: str, desc: bool = False) -> "_Query":
        self._order = (col, desc)
        return self

    def limit(self, n: int) -> "_Query":
        self._limit = n
        return self

    def single(self) -> "_Query":
        self._single = True
        return self

    # ---- run ----
    def _match(self, row: dict[str, Any]) -> bool:
        for kind, col, v in self._filters:
            x = row.get(col)
            if kind == "eq" and str(x) != str(v):
                return False
            if kind == "in" and str(x) not in v:
                return False
            if kind == "gte" and (x is None or str(x) < str(v)):
                return False
            if kind == "lte" and (x is None or str(x) > str(v)):
                return False
            if kind == "is" and not (x is None and v in ("null", None)):
                return False
        return True

    def _rows(self) -> list[dict[str, Any]]:
        table = self._db.tables.setdefault(self._table, {})
        ids = None
        for kind, col, v in self._filters:
            if kind == "eq" and col == "id":
                ids = [str(v)]
            elif kind == "eq" and col in self._db.indexes.get(self._table, ()):
                ids = list(self._db.index_rows(self._table, col, str(v)))
        rows = [table[i] for i in ids if i in table] if ids is not None else list(table.values())
        return [r for r in rows if self._match(r)]

    def execute(self) -> _Result:
        db = self._db
        table = db.tables.setdefault(self._table, {})
        now = db.now()
        if self._op == "insert":
            payloads = self._payload if isinstance(self._payload, list) else [self._payload]
            out = []
            for p in payloads:
                row = dict(p)
                row.setdefault("id", str(uuid.UUID(int=db.next_id())))
                row.setdefault("created_at", now)
                row.setdefault("updated_at", now)
                table[str(row["id"])] = row
                db.index_add(self._table, row)
                out.append(copy.copy(row))
            return _Result(out)
        if self._op == "upsert":
            payloads = self._payload if isinstance(self._payload, list) else [self._payload]
            keys = (self._on_conflict or "id").split(",")
            out = []
            for p in payloads:
                hit = next((r for r in table.values()
                            if all(str(r.get(k)) == str(p.get(k)) for k in keys)), None)
                if hit is None:
                    row = dict(p)
                    row.setdefault("id", str(uuid.UUID(int=db.next_id())))
                    row.setdefault("created_at", now)
                    row["updated_at"] = now
                    table[str(row["id"])] = row
                    db.index_add(self._table, row)
                else:
                    hit.update(p)
                    hit["updated_at"] = now
                    row = hit
                out.append(copy.copy(row))
            return _Result(out)
        rows = self._rows()
        if self._op == "update":
            for r in rows:
                r.update(self._payload)
                r["updated_at"] = now
            return _Result([copy.copy(r) for r in rows])
        if self._op == "delete":
            for r in rows:
                table.pop(str(r["id"]), None)
            return _Result([copy.copy(r) for r in rows])
        if self._order is not None:
            col, desc = self._order
            rows.sort(key=lambda r: (r.get(col) is None, r.get(col)), reverse=desc)
        if self._limit is not None:
            rows = rows[: self._limit]
        if self._single:
            return _Result(copy.copy(rows[0]) if rows else None)
        return _Result([copy.copy(r) for r in rows])


class FakeClient:
    def __init__(self, clock_now: Any) -> None:
        self.tables: dict[str, dict[str, dict[str, Any]]] = {}
        self.indexes: dict[str, tuple[str, ...]] = {"trades": ("setup_id",)}
        self._index: dict[tuple[str, str, str], set[str]] = {}
        self._next = 0
        self._now = clock_now

    def now(self) -> str:
        return self._now().isoformat()

    def next_id(self) -> int:
        self._next += 1
        return (0x1000_0000 + self._next) << 96 | self._next

    def index_add(self, table: str, row: dict[str, Any]) -> None:
        for col in self.indexes.get(table, ()):
            self._index.setdefault((table, col, str(row.get(col))), set()).add(str(row["id"]))

    def index_rows(self, table: str, col: str, value: str) -> set[str]:
        return self._index.get((table, col, value), set())

    def table(self, name: str) -> _Query:
        return _Query(self, name)


class FakeSupabase(SupabaseLogger):
    """The bot's real logger on top of :class:`FakeClient`."""

    def __init__(self, clock_now: Any) -> None:  # noqa: D107 - no network
        self._client = FakeClient(clock_now)  # type: ignore[assignment]
        cfg = self._client.tables.setdefault("bot_config", {})
        for key, value in (("kill_switch", False), ("pause_until", None), ("risk", None),
                           ("max_losses", None), ("trend_filter", None)):
            cfg[key] = {"id": key, "key": key, "value": value,
                        "created_at": datetime.now(timezone.utc).isoformat()}
