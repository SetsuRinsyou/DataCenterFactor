#!/usr/bin/env python3
"""Download Tushare one-minute bars for stock-date pairs in the daily market table."""

import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import requests

from import_minute_data import COLUMNS, DATABASE_PATH


SOURCE_DATABASE = DATABASE_PATH.with_name("src_data.duckdb")
FIRST_MINUTE_DATE = "20100101"
DATES_PER_REQUEST = 30
REQUEST_INTERVAL_SECONDS = 0.14


def fetch_minutes(session, token, code, dates):
    """Return one stock's raw bars for the requested daily-market dates."""
    start = datetime.strptime(dates[0], "%Y%m%d").date()
    end = datetime.strptime(dates[-1], "%Y%m%d").date()
    for attempt in range(3):
        try:
            response = session.post(
                "https://api.tushare.pro",
                json={
                    "api_name": "stk_mins",
                    "token": token,
                    "params": {
                        "ts_code": code,
                        "freq": "1min",
                        "start_date": f"{start} 09:00:00",
                        "end_date": f"{end} 15:00:00",
                    },
                    "fields": ",".join(COLUMNS),
                },
                timeout=(8, 45),
                allow_redirects=False,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == 2:
                raise RuntimeError(type(exc).__name__) from None
        else:
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt == 2 or response.status_code == 429:
                raise RuntimeError(f"Tushare HTTP {response.status_code}")
        time.sleep(2 ** (attempt + 1))

    response.raise_for_status()
    result = response.json()
    if result.get("code") != 0:
        message = str(result.get("msg") or "").replace(token, "[redacted]")
        raise RuntimeError(f"Tushare code {result.get('code')}: {message}")

    data = result.get("data") or {}
    items = data.get("items") or []
    if not items:
        return pd.DataFrame(columns=COLUMNS), dates
    if len(items) >= 8000:
        raise ValueError("Response reached the API row limit")
    frame = pd.DataFrame(items, columns=data["fields"])[COLUMNS].copy()
    if not frame["ts_code"].eq(code).all():
        raise ValueError("Response stock code does not match the request")
    frame["trade_time"] = pd.to_datetime(
        frame["trade_time"], format="%Y-%m-%d %H:%M:%S", errors="raise"
    )
    trade_dates = frame["trade_time"].dt.strftime("%Y%m%d")
    if frame["trade_time"].isna().any() or not trade_dates.between(dates[0], dates[-1]).all():
        raise ValueError("Response contains invalid or out-of-range timestamps")
    frame = frame[trade_dates.isin(dates)].copy()
    missing_dates = sorted(set(dates) - set(trade_dates))
    for column in COLUMNS[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
    if not np.isfinite(frame[COLUMNS[2:]].to_numpy()).all():
        raise ValueError("Response contains non-finite prices, volume or amount")
    if frame["trade_time"].duplicated().any():
        raise ValueError("Response contains duplicate minute keys")
    return frame, missing_dates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default=FIRST_MINUTE_DATE, metavar="YYYYMMDD")
    parser.add_argument("--end-date", default="99991231", metavar="YYYYMMDD")
    parser.add_argument("--codes", nargs="+", help="Omit to use all stocks in the daily market")
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
    for date in (args.start_date, args.end_date):
        try:
            if datetime.strptime(date, "%Y%m%d").strftime("%Y%m%d") != date:
                raise ValueError
        except ValueError:
            parser.error("Dates must use YYYYMMDD")
    if not FIRST_MINUTE_DATE <= args.start_date <= args.end_date:
        parser.error(f"Date range must begin on or after {FIRST_MINUTE_DATE}")
    if args.database.resolve() == SOURCE_DATABASE.resolve():
        parser.error("Minute output must use a separate database")
    token = os.environ.get("TUSHARE_MINUTE_API_KEY", "").strip()
    if not token:
        raise SystemExit("Please set the TUSHARE_MINUTE_API_KEY environment variable")

    with TemporaryDirectory(prefix="dcf_minute_plan_") as temporary:
        plan_path = str(Path(temporary) / "targets.parquet").replace("'", "''")
        with duckdb.connect(str(SOURCE_DATABASE), read_only=True) as source:
            source.execute(
                f"""
                COPY (
                    WITH dates AS (
                        SELECT DISTINCT trade_date FROM market WHERE trade_date BETWEEN ? AND ?
                    ), windows AS (
                        SELECT trade_date,
                            (row_number() OVER (ORDER BY trade_date) - 1) // {DATES_PER_REQUEST} AS batch
                        FROM dates
                    )
                    SELECT ts_code, list(trade_date ORDER BY trade_date) AS dates
                    FROM market JOIN windows USING (trade_date)
                    WHERE (?::VARCHAR[] IS NULL OR list_contains(?::VARCHAR[], ts_code))
                    GROUP BY ts_code, batch
                    ORDER BY batch DESC, ts_code
                ) TO '{plan_path}' (FORMAT PARQUET)
                """,
                [args.start_date, args.end_date, args.codes, args.codes],
            )

        with (
            duckdb.connect() as plan,
            duckdb.connect(str(args.database)) as target,
            requests.Session() as session,
        ):
            total, pairs = plan.execute(
                f"SELECT count(*), coalesce(sum(len(dates)), 0) FROM read_parquet('{plan_path}')"
            ).fetchone()
            print(f"TARGET database={args.database} request_batches={total:,} stock_dates={pairs:,}")
            plan.execute(f"SELECT ts_code, dates FROM read_parquet('{plan_path}')")
            target.execute("""
                CREATE TABLE IF NOT EXISTS market_1min (
                    ts_code VARCHAR NOT NULL, trade_time TIMESTAMP NOT NULL,
                    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
                    vol DOUBLE, amount DOUBLE,
                    PRIMARY KEY (ts_code, trade_time)
                )
            """)
            target.execute("""
                CREATE TABLE IF NOT EXISTS market_1min_download_progress (
                    ts_code VARCHAR, start_date VARCHAR, end_date VARCHAR,
                    source_rows INTEGER NOT NULL, missing_dates VARCHAR[] NOT NULL,
                    PRIMARY KEY (ts_code, start_date, end_date)
                )
            """)
            completed = set(target.execute("""
                SELECT ts_code, start_date, end_date FROM market_1min_download_progress
            """).fetchall())
            processed = inserted = skipped = missing = 0
            while batches := plan.fetchmany(256):
                for code, dates in batches:
                    key = (code, dates[0], dates[-1])
                    if key in completed:
                        skipped += 1
                        continue
                    try:
                        frame, missing_dates = fetch_minutes(session, token, code, dates)
                        target.begin()
                        try:
                            new_rows = 0
                            if not frame.empty:
                                target.register("minute_batch", frame)
                                try:
                                    new_rows = target.execute("""
                                        INSERT OR IGNORE INTO market_1min BY NAME
                                        SELECT * FROM minute_batch
                                    """).fetchone()[0]
                                finally:
                                    target.unregister("minute_batch")
                            target.execute(
                                "INSERT INTO market_1min_download_progress VALUES (?, ?, ?, ?, ?)",
                                [*key, len(frame), missing_dates],
                            )
                            target.commit()
                        except Exception:
                            target.rollback()
                            raise
                    except Exception as exc:
                        message = str(exc).replace(token, "[redacted]")
                        raise RuntimeError(f"{code} {dates[0]}..{dates[-1]}: {message}") from None
                    processed += 1
                    inserted += new_rows
                    missing += len(missing_dates)
                    if processed == 1 or processed % 100 == 0:
                        print(
                            f"[{processed + skipped:,}/{total:,}] {code} "
                            f"{dates[0]}..{dates[-1]} inserted={inserted:,} "
                            f"missing_stock_dates={missing:,}"
                        )
                    time.sleep(REQUEST_INTERVAL_SECONDS)
            print(f"SUMMARY processed={processed:,} skipped={skipped:,} inserted={inserted:,} "
                  f"missing_stock_dates={missing:,}")


if __name__ == "__main__":
    main()
