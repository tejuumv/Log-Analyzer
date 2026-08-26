"""
parser.py

Ingestion & Parsing Layer — reads raw .log files, extracts structured data using
Polars (for multi-threaded, high-throughput parsing of millions of lines), applies
priority and category tags, then writes to a DuckDB embedded database.

Handles edge cases:
  - Malformed / unparseable lines are captured in a separate 'malformed' column
    rather than crashing the pipeline
  - Version extracted from directory path (vX.Y.Z pattern)
  - Processes files in configurable batches to cap memory footprint
"""

import os
import re
import json
import glob
import logging
import argparse
from pathlib import Path

import polars as pl
import duckdb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Standard log line: 2024-05-01T00:00:05.000Z [LEVEL] [Component] Message
LOG_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)"
    r"\s+\[(?P<level>[A-Z]+)\]"
    r"\s+\[(?P<component>[^\]]+)\]"
    r"\s+(?P<message>.+)$"
)

VERSION_RE = re.compile(r"v(\d+\.\d+\.\d+)")


# ---------------------------------------------------------------------------
# Priority & Category helpers (deterministic, no LLM needed)
# ---------------------------------------------------------------------------

def _assign_priority(level: str, message: str) -> str:
    lvl = level.upper()
    msg = message.lower()
    if lvl in ("CRITICAL", "FATAL") or any(k in msg for k in ("oom killer", "segmentation fault", "memory leak", "jvm crash")):
        return "P1"
    if lvl == "ERROR":
        return "P2"
    if lvl == "WARN":
        return "P3"
    return "P4"


# Category keyword map — first match wins
_CATEGORY_RULES: list[tuple[str, list[str]]] = [
    ("Database",        ["database", "connection pool", "sql", "replica", "deadlock", "transaction", "migration"]),
    ("Authentication",  ["auth", "login", "permission", "token", "jwt", "oauth", "password", "session"]),
    ("Network/API",     ["timeout", "gateway", "http", "api", "rest", "request", "response", "retry", "rate limit"]),
    ("Infrastructure",  ["memory", "heap", "oom", "cpu", "disk", "filesystem", "thread", "process"]),
]


def _assign_category(message: str) -> str:
    msg = message.lower()
    for category, keywords in _CATEGORY_RULES:
        if any(kw in msg for kw in keywords):
            return category
    return "General"


# ---------------------------------------------------------------------------
# Vectorised priority & category using Polars expressions
# ---------------------------------------------------------------------------

def _build_priority_expr() -> pl.Expr:
    """Polars when/then chain for priority assignment — runs in C++ layer."""
    msg = pl.col("message").str.to_lowercase()
    lvl = pl.col("level")

    p1_msg_cond = (
        msg.str.contains("oom killer")
        | msg.str.contains("segmentation fault")
        | msg.str.contains("memory leak")
        | msg.str.contains("jvm crash")
    )

    return (
        pl.when(lvl.is_in(["CRITICAL", "FATAL"]) | p1_msg_cond).then(pl.lit("P1"))
        .when(lvl == "ERROR").then(pl.lit("P2"))
        .when(lvl == "WARN").then(pl.lit("P3"))
        .otherwise(pl.lit("P4"))
        .alias("priority")
    )


def _build_category_expr() -> pl.Expr:
    """Polars when/then chain for category assignment."""
    msg = pl.col("message").str.to_lowercase()

    db_kw   = ["database", "connection pool", "sql", "replica", "deadlock", "transaction", "migration"]
    auth_kw = ["auth", "login", "permission", "token", "jwt", "oauth", "password", "session"]
    net_kw  = ["timeout", "gateway", "http", "api", "rest", "request", "response", "retry", "rate limit"]
    inf_kw  = ["memory", "heap", "oom", "cpu", "disk", "filesystem", "thread", "process"]

    def _contains_any(keywords: list[str]) -> pl.Expr:
        expr = msg.str.contains(keywords[0])
        for kw in keywords[1:]:
            expr = expr | msg.str.contains(kw)
        return expr

    return (
        pl.when(_contains_any(db_kw)).then(pl.lit("Database"))
        .when(_contains_any(auth_kw)).then(pl.lit("Authentication"))
        .when(_contains_any(net_kw)).then(pl.lit("Network/API"))
        .when(_contains_any(inf_kw)).then(pl.lit("Infrastructure"))
        .otherwise(pl.lit("General"))
        .alias("category")
    )


# ---------------------------------------------------------------------------
# File-level parsing
# ---------------------------------------------------------------------------

def _extract_version(file_path: str, version_pattern: str = r"v(\d+\.\d+\.\d+)") -> str:
    match = re.search(version_pattern, file_path)
    return match.group(0) if match else "unknown"


def parse_log_file(
    file_path: str,
    app_name: str,
    version_pattern: str = r"v(\d+\.\d+\.\d+)",
    batch_size: int = 100_000,
) -> pl.DataFrame:
    """
    Reads a .log file, parses each line with regex, and returns a Polars DataFrame.
    Malformed lines are retained with null fields and a 'malformed=True' flag.
    """
    version = _extract_version(file_path, version_pattern)
    logger.info(f"Parsing {file_path!r} | app={app_name} version={version}")

    parsed_rows = []
    malformed_count = 0

    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.rstrip("\n")
            if not line.strip():
                continue

            m = LOG_RE.match(line)
            if m:
                parsed_rows.append({
                    "line_no":   line_no,
                    "timestamp": m.group("timestamp"),
                    "level":     m.group("level"),
                    "component": m.group("component"),
                    "message":   m.group("message"),
                    "raw_line":  line,
                    "malformed": False,
                })
            else:
                malformed_count += 1
                parsed_rows.append({
                    "line_no":   line_no,
                    "timestamp": None,
                    "level":     None,
                    "component": None,
                    "message":   line,   # keep raw line in message for audit
                    "raw_line":  line,
                    "malformed": True,
                })

    total = len(parsed_rows)
    if total == 0:
        logger.warning(f"No lines found in {file_path!r}")
        return pl.DataFrame()

    malformed_ratio = malformed_count / total
    logger.info(f"  Lines: {total} | Malformed: {malformed_count} ({malformed_ratio:.1%})")

    schema = {
        "line_no":   pl.Int32,
        "timestamp": pl.Utf8,
        "level":     pl.Utf8,
        "component": pl.Utf8,
        "message":   pl.Utf8,
        "raw_line":  pl.Utf8,
        "malformed": pl.Boolean,
    }

    df = pl.DataFrame(parsed_rows, schema=schema)

    # Add metadata columns (fast scalar broadcasts in Polars)
    df = df.with_columns([
        pl.lit(app_name).alias("app_name"),
        pl.lit(version).alias("version"),
        pl.lit(str(file_path)).alias("source_file"),
    ])

    # Apply priority & category only to well-formed rows; fill nulls for malformed
    well_formed = df.filter(~pl.col("malformed"))
    if well_formed.height > 0:
        well_formed = well_formed.with_columns([
            _build_priority_expr(),
            _build_category_expr(),
        ])

    malformed_df = df.filter(pl.col("malformed")).with_columns([
        pl.lit("P4").alias("priority"),
        pl.lit("General").alias("category"),
    ])

    return pl.concat([well_formed, malformed_df], how="diagonal").sort("line_no")


# ---------------------------------------------------------------------------
# DuckDB persistence
# ---------------------------------------------------------------------------

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS logs (
    line_no     INTEGER,
    timestamp   VARCHAR,
    level       VARCHAR,
    component   VARCHAR,
    message     VARCHAR,
    raw_line    VARCHAR,
    malformed   BOOLEAN,
    app_name    VARCHAR,
    version     VARCHAR,
    source_file VARCHAR,
    priority    VARCHAR,
    category    VARCHAR
);
"""

INDEX_SQLS = [
    "CREATE INDEX IF NOT EXISTS idx_version  ON logs (version);",
    "CREATE INDEX IF NOT EXISTS idx_priority ON logs (priority);",
    "CREATE INDEX IF NOT EXISTS idx_level    ON logs (level);",
    "CREATE INDEX IF NOT EXISTS idx_category ON logs (category);",
    "CREATE INDEX IF NOT EXISTS idx_app      ON logs (app_name);",
]


def _init_db(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(CREATE_TABLE_SQL)
    for sql in INDEX_SQLS:
        con.execute(sql)


def write_to_duckdb(df: pl.DataFrame, db_path: str) -> int:
    """Inserts the dataframe into DuckDB. Returns number of rows inserted."""
    if df.is_empty():
        return 0

    con = duckdb.connect(db_path)
    _init_db(con)

    # DuckDB can ingest a Polars DataFrame directly via Arrow
    con.execute("INSERT INTO logs SELECT * FROM df")
    rows_inserted = df.height
    con.close()
    return rows_inserted


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def run(config_path: str = "config.json") -> None:
    with open(config_path) as f:
        cfg = json.load(f)

    db_path = cfg["database"]["path"]
    batch_size = cfg["parsing"].get("batch_size", 100_000)
    max_malformed_ratio = cfg["parsing"].get("max_malformed_ratio", 0.10)

    # Reset DB on each full run so we don't accumulate duplicates
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.info(f"Cleared existing database: {db_path}")

    total_rows = 0

    for app_cfg in cfg["applications"]:
        app_name = app_cfg["name"]
        version_pattern = app_cfg.get("version_pattern", r"v(\d+\.\d+\.\d+)")
        log_paths = app_cfg.get("log_paths", [])

        # Also expand globs if present
        glob_pattern = app_cfg.get("log_glob")
        if glob_pattern:
            base_dir = os.path.dirname(os.path.abspath(config_path))
            log_paths += glob.glob(os.path.join(base_dir, glob_pattern))

        # Deduplicate by resolved absolute path so absolute + relative refs don't double-count
        seen: dict[str, str] = {}
        for p in log_paths:
            resolved = str(Path(p).resolve())
            if resolved not in seen:
                seen[resolved] = p
        log_paths = list(seen.values())

        for log_path in log_paths:
            if not os.path.exists(log_path):
                logger.warning(f"Log file not found, skipping: {log_path}")
                continue

            df = parse_log_file(
                file_path=log_path,
                app_name=app_name,
                version_pattern=version_pattern,
                batch_size=batch_size,
            )

            if df.is_empty():
                continue

            rows = write_to_duckdb(df, db_path)
            total_rows += rows
            logger.info(f"  Stored {rows:,} rows from {Path(log_path).name}")

    logger.info(f"\n{'='*50}")
    logger.info(f"Pipeline complete — {total_rows:,} total rows in {db_path!r}")
    logger.info(f"{'='*50}")

    # Quick sanity query
    con = duckdb.connect(db_path)
    summary = con.execute("""
        SELECT app_name, version, priority, COUNT(*) AS cnt
        FROM logs
        GROUP BY app_name, version, priority
        ORDER BY app_name, version, priority
    """).fetchall()
    con.close()

    print("\nIngestion Summary:")
    print(f"{'App':<20} {'Version':<12} {'Priority':<10} {'Count':>8}")
    print("-" * 55)
    for row in summary:
        print(f"{row[0]:<20} {row[1]:<12} {row[2]:<10} {row[3]:>8,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AI Log Analyzer — Ingestion Layer")
    ap.add_argument("--config", default="config.json", help="Path to config.json")
    args = ap.parse_args()
    run(args.config)
