"""Incrementally index native vLLM per-iteration records into one SQLite database per host."""

from collections import Counter
import hashlib
import os
import sqlite3
from datetime import datetime
from functools import lru_cache
import re


ANSI = re.compile(rb"\x1b\[[0-9;]*m")
STAMP = re.compile(rb"\b(?:INFO|WARNING|ERROR|DEBUG) (\d{2}-\d{2} \d{2}:\d{2}:\d{2}) ")
ITERATION = re.compile(
    rb"\[loggers\.py:\d+\]\s+Engine (\d+): Iteration\((\d+)\): "
    rb"(\d+) context requests, \d+ context tokens, (\d+) generation requests, "
    rb"\d+ generation tokens, iteration elapsed time:"
)


@lru_cache(maxsize=4096)
def log_second(stamp, window_start):
    # vLLM emits local time without year. Use the year closest to the allocation.
    day = stamp.decode()
    ref_year = datetime.fromtimestamp(window_start).year
    times = []
    for year in range(ref_year - 1, ref_year + 2):
        try:
            times.append(datetime.fromisoformat(f"{year}-{day}").timestamp())
        except ValueError:
            continue
    return min(times, key=lambda t: abs(t - window_start)) if times else None


SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, endpoint TEXT, device INTEGER, inode INTEGER, size INTEGER,
    mtime_ns INTEGER, offset INTEGER, last_idx INTEGER, last_second INTEGER,
    unknown_timestamp INTEGER, tail_signature BLOB
);
CREATE TABLE IF NOT EXISTS bins (
    path TEXT, second INTEGER, generation INTEGER, steps INTEGER,
    PRIMARY KEY(path, second)
);
CREATE TABLE IF NOT EXISTS errors (
    path TEXT, second INTEGER, previous_second INTEGER, kind TEXT, amount INTEGER
);
CREATE INDEX IF NOT EXISTS error_scan ON errors(path,second);
"""


def remove_file(con, path):
    con.execute("DELETE FROM bins WHERE path=?", (path,))
    con.execute("DELETE FROM errors WHERE path=?", (path,))
    con.execute("DELETE FROM files WHERE path=?", (path,))


def update_file(con, path, endpoint, anchor, chunk_size):
    """The committed offset stops at a newline. Replaying an appended tail counts each step once."""
    key = str(path)
    previous = con.execute(
        "SELECT device,inode,size,mtime_ns,offset,last_idx,last_second,unknown_timestamp,endpoint,tail_signature "
        "FROM files WHERE path=?", (key,)
    ).fetchone()
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        if previous and (previous[:2] != (stat.st_dev, stat.st_ino) or previous[2] > stat.st_size
                         or previous[8] != endpoint or
                         (previous[2] == stat.st_size and previous[3] != stat.st_mtime_ns)):
            remove_file(con, key)
            previous = None
        if previous and previous[2:4] == (stat.st_size, stat.st_mtime_ns):
            return 0, False
        if previous and previous[4] > 0:
            offset = previous[4]
            stream.seek(max(0, offset-256))
            if hashlib.sha256(stream.read(min(256,offset))).digest() != previous[9]:
                remove_file(con,key)
                previous = None
        offset, last_idx, last_second, unknown = previous[4:8] if previous else (0, None, None, 0)
        stream.seek(offset)
        start_offset = offset
        bins = {}
        errors = Counter()
        limit = min(stat.st_size, offset + chunk_size)
        while offset < limit:
            line = stream.readline(stat.st_size - offset)
            if not line.endswith(b"\n"):
                break
            offset += len(line)
            if b"Iteration(" not in line or b"loggers.py:" not in line:
                continue
            line = ANSI.sub(b"", line)
            stamp = STAMP.search(line)
            second = log_second(stamp[1], anchor) if stamp else None
            if second is None:
                unknown += 1
                continue
            second = int(second)
            match = ITERATION.search(line)
            if match is None:
                errors[second, second, "unparsed"] += 1
                continue
            engine, idx, _, generation = map(int, match.groups())
            if engine != 0:
                # These experiments have a dedicated single-engine server for each GPU.
                errors[second, second, "unexpected_engine"] += 1
                continue
            if last_idx is not None:
                if idx <= last_idx:
                    errors[second, last_second, "nonincreasing_index"] += 1
                elif idx > last_idx + 1:
                    errors[second, last_second, "missing_indices"] += idx - last_idx - 1
                if second < last_second:
                    errors[second, second, "clock_reversal"] += 1
            last_idx, last_second = idx, second
            totals = bins.setdefault(second, [0, 0])
            totals[0] += generation
            totals[1] += 1
        con.executemany(
            "INSERT INTO bins VALUES (?,?,?,?) ON CONFLICT(path,second) DO UPDATE SET "
            "generation=generation+excluded.generation,steps=steps+excluded.steps",
            ((key, second, *values) for second, values in bins.items())
        )
        con.executemany("INSERT INTO errors VALUES (?,?,?,?,?)",
                        ((key, *event, amount) for event, amount in errors.items()))
        stream.seek(max(0,offset-256))
        signature = hashlib.sha256(stream.read(min(256,offset))).digest()
        has_more = offset >= limit and offset < stat.st_size
        size_seen = offset if has_more else stat.st_size
        con.execute("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (key, endpoint, stat.st_dev, stat.st_ino, size_seen, stat.st_mtime_ns,
                     offset, last_idx, last_second, unknown, signature))
    return offset - start_offset, has_more


def host_index(job, host, index, anchor, chunk_size=64*1024*1024):
    fleet = job / "nodes" / host / "fleet"
    urls = (fleet / "endpoints").read_text().split()
    if len(urls) != len(set(urls)) or not urls:
        raise ValueError(f"duplicate or empty endpoint manifest: {fleet}")
    con = sqlite3.connect(index, timeout=90)
    try:
        con.executescript(SCHEMA)
        found = set()
        parsed = 0
        for gpu, url in enumerate(urls):
            paths = [fleet / f"vllm-{gpu}.log"]
            paths.extend(fleet.glob(f"vllm-{gpu}-restart-*.log"))
            for path in paths:
                if path.is_file():
                    found.add(str(path))
                    while True:
                        with con:
                            con.execute("BEGIN IMMEDIATE")
                            amount, more = update_file(con, path, url, anchor, chunk_size)
                        parsed += amount
                        if not more:
                            break
        con.execute("BEGIN IMMEDIATE")
        for key, in con.execute("SELECT path FROM files").fetchall():
            if key not in found:
                remove_file(con, key)
        con.commit()
        return {"host": host, "bytes_indexed": parsed, "log_files": len(found)}
    finally:
        con.close()


def host_phase(index, expected, lower, upper):
    """Collapse any restart segments into a single per-GPU mean within each second."""
    by_second = {}
    per_endpoint = {}
    con = sqlite3.connect(f"file:{index}?mode=ro", uri=True)
    try:
        for url in sorted(expected):
            unknown = 0
            files = []
            for path, bad in con.execute("SELECT path,unknown_timestamp FROM files WHERE endpoint=?", (url,)):
                files.append(path)
                unknown += bad
            errors = dict(con.execute(
                "SELECT kind,SUM(amount) FROM errors JOIN files USING(path) WHERE endpoint=? AND "
                "second>=? AND second<? AND previous_second>=? AND previous_second<? GROUP BY kind",
                (url, lower, upper, lower, upper)))
            segments, rows = con.execute(
                "SELECT COUNT(DISTINCT path),COALESCE(SUM(steps),0) FROM bins JOIN files USING(path) "
                "WHERE endpoint=? AND second>=? AND second<?", (url, lower, upper)).fetchone()
            observed = 0
            for second, generation, steps in con.execute(
                "SELECT second,SUM(generation),SUM(steps) FROM bins JOIN files USING(path) "
                "WHERE endpoint=? AND second>=? AND second<? GROUP BY second", (url, lower, upper)):
                values = by_second.setdefault(second, [0.0, 0, steps, steps])
                values[0] += generation / steps
                values[1] += 1
                values[2] = min(values[2], steps)
                values[3] = max(values[3], steps)
                observed += 1
            per_endpoint[url] = {"segments_with_steps": segments, "logs_present": len(files),
                                 "steps": rows, "observed_seconds": observed, "errors": errors,
                                 "untimed_rows_anywhere_in_logs": unknown}
    finally:
        con.close()
    return by_second, per_endpoint
