#!/usr/bin/env python3
"""Serve the local ASCII crop labeling and review suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = ROOT / "gallery"
DEFAULT_SOURCE_DB = Path("/media/ath/video/ascii-datasets/gallery/gallery.db")
DEFAULT_LABEL_DB = ROOT / "manifests" / "crop_labels.db"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bounded_int(
    params: dict[str, list[str]], name: str, default: int, low: int, high: int
) -> int:
    try:
        value = int((params.get(name) or [str(default)])[0])
    except ValueError:
        value = default
    return max(low, min(value, high))


def quote_fts(query: str) -> str:
    tokens = [token.replace('"', "").strip() for token in query.split()]
    return " ".join(f'"{token}"' for token in tokens if token)


class CropData:
    def __init__(self, source_db: Path, label_db: Path):
        self.source_db = source_db
        self.label_db = label_db
        label_db.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_labels()

    def open_source(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.source_db}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def open_labels(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.label_db)
        con.row_factory = sqlite3.Row
        return con

    def initialize_labels(self) -> None:
        with self.open_labels() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS crops (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    crop_sha256 TEXT NOT NULL,
                    x INTEGER NOT NULL,
                    y INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    unicode_policy TEXT NOT NULL DEFAULT 'preserve',
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending', 'accepted', 'rejected')),
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS crops_source_id ON crops(source_id);
                CREATE INDEX IF NOT EXISTS crops_status ON crops(status);
                """
            )

    @staticmethod
    def source_payload(row: sqlite3.Row, include_content: bool = True) -> dict:
        keys = (
            "id", "dataset", "split", "category", "variant", "title", "prompt",
            "labels", "charsets", "chartypes", "width", "height", "has_ansi",
            "source_ref",
        )
        payload = {key: row[key] for key in keys}
        if include_content:
            payload["content"] = row["content"]
            payload["sha256"] = sha256_text(row["content"])
        return payload

    def stats(self) -> dict:
        with self.open_source() as con:
            sources = con.execute(
                "SELECT COUNT(*) FROM items WHERE has_ansi = 0"
            ).fetchone()[0]
            datasets = [
                dict(row)
                for row in con.execute(
                    "SELECT dataset, COUNT(*) count FROM items WHERE has_ansi = 0 "
                    "GROUP BY dataset ORDER BY count DESC"
                )
            ]
        with self.open_labels() as con:
            counts = {
                row["status"]: row["count"]
                for row in con.execute(
                    "SELECT status, COUNT(*) count FROM crops GROUP BY status"
                )
            }
            crops = con.execute("SELECT COUNT(*) FROM crops").fetchone()[0]
        return {
            "sources": sources,
            "crops": crops,
            "pending": counts.get("pending", 0),
            "accepted": counts.get("accepted", 0),
            "rejected": counts.get("rejected", 0),
            "datasets": datasets,
            "label_db": str(self.label_db),
        }

    def sources(self, params: dict[str, list[str]]) -> dict:
        query = (params.get("query") or [""])[0].strip()
        dataset = (params.get("dataset") or [""])[0].strip()
        limit = bounded_int(params, "limit", 1, 1, 24)
        offset = bounded_int(params, "offset", 0, 0, 10_000_000)
        min_width = bounded_int(params, "min_width", 16, 1, 100_000)
        min_height = bounded_int(params, "min_height", 8, 1, 100_000)

        where = ["items.has_ansi = 0", "items.width >= ?", "items.height >= ?"]
        values: list[object] = [min_width, min_height]
        join = ""
        order = "items.id"
        if query:
            join = "JOIN items_fts ON items_fts.rowid = items.id"
            where.append("items_fts MATCH ?")
            values.append(quote_fts(query))
            order = "bm25(items_fts), items.id"
        if dataset:
            where.append("items.dataset = ?")
            values.append(dataset)
        where_sql = " AND ".join(where)
        with self.open_source() as con:
            total = con.execute(
                f"SELECT COUNT(*) FROM items {join} WHERE {where_sql}", values
            ).fetchone()[0]
            rows = con.execute(
                f"SELECT items.* FROM items {join} WHERE {where_sql} "
                f"ORDER BY {order} LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
        return {
            "total": total,
            "offset": offset,
            "items": [self.source_payload(row) for row in rows],
        }

    def random_source(self, params: dict[str, list[str]]) -> dict | None:
        filters = dict(params)
        filters["limit"] = ["1"]
        initial = self.sources({**filters, "offset": ["0"]})
        if not initial["total"]:
            return None
        filters["offset"] = [str(random.randrange(initial["total"]))]
        result = self.sources(filters)
        return result["items"][0] if result["items"] else None

    def source(self, source_id: int) -> dict | None:
        with self.open_source() as con:
            row = con.execute(
                "SELECT * FROM items WHERE id = ? AND has_ansi = 0", (source_id,)
            ).fetchone()
        return self.source_payload(row) if row else None

    def create_crop(self, payload: dict) -> dict:
        source_id = int(payload["source_id"])
        x = max(0, int(payload["x"]))
        y = max(0, int(payload["y"]))
        width = max(1, min(int(payload["width"]), 4096))
        height = max(1, min(int(payload["height"]), 4096))
        source = self.source(source_id)
        if source is None:
            raise ValueError("Source artwork does not exist or contains ANSI.")

        lines = source["content"].replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if y >= len(lines):
            raise ValueError("Crop begins below the source artwork.")
        max_width = max((len(line) for line in lines), default=0)
        if x >= max_width:
            raise ValueError("Crop begins to the right of the source artwork.")
        height = min(height, len(lines) - y)
        width = min(width, max_width - x)
        crop_lines = [line[x : x + width].ljust(width) for line in lines[y : y + height]]
        content = "\n".join(crop_lines)
        timestamp = now_iso()
        status = payload.get("status", "pending")
        if status not in {"pending", "accepted", "rejected"}:
            status = "pending"
        notes = str(payload.get("notes", ""))[:4000]

        with self.open_labels() as con:
            cursor = con.execute(
                """
                INSERT INTO crops (
                    source_id, source_sha256, crop_sha256, x, y, width, height,
                    content, unicode_policy, status, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'preserve', ?, ?, ?, ?)
                """,
                (
                    source_id, source["sha256"], sha256_text(content), x, y,
                    width, height, content, status, notes, timestamp, timestamp,
                ),
            )
            crop_id = cursor.lastrowid
        return self.crop(crop_id)

    def update_crop(self, crop_id: int, payload: dict) -> dict | None:
        fields: list[str] = []
        values: list[object] = []
        if "status" in payload:
            status = str(payload["status"])
            if status not in {"pending", "accepted", "rejected"}:
                raise ValueError("Invalid crop status.")
            fields.append("status = ?")
            values.append(status)
        if "notes" in payload:
            fields.append("notes = ?")
            values.append(str(payload["notes"])[:4000])
        if not fields:
            return self.crop(crop_id)
        fields.append("updated_at = ?")
        values.append(now_iso())
        values.append(crop_id)
        with self.open_labels() as con:
            con.execute(f"UPDATE crops SET {', '.join(fields)} WHERE id = ?", values)
        return self.crop(crop_id)

    def crop(self, crop_id: int) -> dict | None:
        with self.open_labels() as con:
            row = con.execute("SELECT * FROM crops WHERE id = ?", (crop_id,)).fetchone()
        return dict(row) if row else None

    def review_crops(self, params: dict[str, list[str]]) -> dict:
        limit = bounded_int(params, "limit", 12, 1, 24)
        offset = bounded_int(params, "offset", 0, 0, 10_000_000)
        status = (params.get("status") or ["all"])[0]
        where = "" if status == "all" else "WHERE status = ?"
        values: list[object] = [] if status == "all" else [status]
        with self.open_labels() as con:
            total = con.execute(
                f"SELECT COUNT(*) FROM crops {where}", values
            ).fetchone()[0]
            rows = con.execute(
                f"SELECT * FROM crops {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()

        source_ids = [row["source_id"] for row in rows]
        sources: dict[int, dict] = {}
        if source_ids:
            placeholders = ",".join("?" for _ in source_ids)
            with self.open_source() as con:
                source_rows = con.execute(
                    f"SELECT * FROM items WHERE id IN ({placeholders})", source_ids
                ).fetchall()
            sources = {
                row["id"]: self.source_payload(row) for row in source_rows
            }
        items = []
        for row in rows:
            item = dict(row)
            item["source"] = sources.get(row["source_id"])
            items.append(item)
        return {"total": total, "offset": offset, "items": items}


class CropHandler(SimpleHTTPRequestHandler):
    data: CropData

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        try:
            if parsed.path == "/api/stats":
                return self.send_json(self.data.stats())
            if parsed.path == "/api/sources":
                return self.send_json(self.data.sources(params))
            if parsed.path == "/api/source/random":
                item = self.data.random_source(params)
                return self.send_json(item or {}, status=200 if item else 404)
            if parsed.path.startswith("/api/source/"):
                item = self.data.source(int(parsed.path.rsplit("/", 1)[1]))
                return self.send_json(item or {}, status=200 if item else 404)
            if parsed.path == "/api/crops":
                return self.send_json(self.data.review_crops(params))
        except (KeyError, TypeError, ValueError, sqlite3.Error) as exc:
            return self.send_json({"error": str(exc)}, status=400)
        if parsed.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            payload = self.read_json()
            if parsed.path == "/api/crops":
                return self.send_json(self.data.create_crop(payload), status=201)
        except (KeyError, TypeError, ValueError, sqlite3.Error, json.JSONDecodeError) as exc:
            return self.send_json({"error": str(exc)}, status=400)
        self.send_error(404)

    def do_PATCH(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path.startswith("/api/crop/"):
                crop_id = int(parsed.path.rsplit("/", 1)[1])
                item = self.data.update_crop(crop_id, self.read_json())
                return self.send_json(item or {}, status=200 if item else 404)
        except (TypeError, ValueError, sqlite3.Error, json.JSONDecodeError) as exc:
            return self.send_json({"error": str(exc)}, status=400)
        self.send_error(404)

    def read_json(self) -> dict:
        length = min(int(self.headers.get("Content-Length", "0")), 1_000_000)
        return json.loads(self.rfile.read(length) or b"{}")

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        if self.server.verbose:
            super().log_message(format, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8052)
    parser.add_argument("--db", type=Path, default=DEFAULT_SOURCE_DB)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABEL_DB)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"Source database is missing: {args.db}")

    CropHandler.data = CropData(args.db, args.labels)
    server = ThreadingHTTPServer((args.host, args.port), CropHandler)
    server.verbose = args.verbose
    print(f"ASCII crop suite: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
