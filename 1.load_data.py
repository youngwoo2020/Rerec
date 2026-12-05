import pandas as pd
import numpy as np
import re
import duckdb, os
# ---- shared settings (set once in Colab: %env DATASET=beauty / %env MONTHS=12) ----
DATASET = os.environ.get("DATASET", "beauty")                 # beauty | toys | movies
MONTHS  = os.environ.get("MONTHS", "")                        # "" = full period, "12" = 1Y, "24" = 2Y
RECENT  = f"recent{MONTHS}_" if MONTHS else ""
CATEGORY = {"beauty": "Beauty_and_Personal_Care", "toys": "Toys_and_Games",
            "movies": "Movies_and_TV"}[DATASET]


os.makedirs("data/handled", exist_ok=True)
PURE_IDS_PATH = f"data/raw/{CATEGORY}.csv.gz"         # 5-core rating_only (pure ids)
REVIEWS_PATH  = f"data/raw/{CATEGORY}.jsonl.gz"       # raw reviews

OUT_PARQUET   = f"data/handled/{DATASET}.parquet"

# Colab: DuckDB spills temp files next to the cwd, which fails on a Google
# Drive mount. Spill to local disk instead.
TMP_DIR = os.environ.get("DUCKDB_TMP", "/tmp/duckdb_tmp")
os.makedirs(TMP_DIR, exist_ok=True)

# ONLY_META=1 skips the review join (e.g. when data/handled/{DATASET}.parquet
# already exists) and builds only the metadata parquet.
ONLY_META = os.environ.get("ONLY_META", "0") == "1"


def connect():
    c = duckdb.connect()
    c.execute(f"PRAGMA threads=8; SET temp_directory='{TMP_DIR}'; SET preserve_insertion_order=false;")
    return c


con = connect()

# 1) pure (CSV) 읽기
con.execute(f"""
CREATE OR REPLACE VIEW pure_src AS
SELECT * FROM read_csv_auto('{PURE_IDS_PATH}', sample_size=-1, ignore_errors=true);
""")

# 2) reviews (JSONL) 읽기
con.execute(f"""
CREATE OR REPLACE VIEW reviews_src AS
SELECT * FROM read_json_auto('{REVIEWS_PATH}', sample_size=-1, ignore_errors=true);
""")

# 3) 키 정규화 (타입/단위 통일)
con.execute("""
CREATE OR REPLACE VIEW pure_norm AS
SELECT
  CAST(user_id AS VARCHAR)      AS user_id,
  CAST(parent_asin AS VARCHAR)  AS parent_asin,
  CAST(rating AS DOUBLE)        AS rating,
  CAST(CASE WHEN CAST(timestamp AS BIGINT) > 100000000000
            THEN CAST(timestamp AS BIGINT)/1000 ELSE CAST(timestamp AS BIGINT) END AS BIGINT) AS ts
FROM pure_src;
""")

con.execute("""
CREATE OR REPLACE VIEW reviews_norm AS
SELECT
  CAST(user_id AS VARCHAR)      AS user_id,
  CAST(parent_asin AS VARCHAR)  AS parent_asin,
  CAST(rating AS DOUBLE)        AS rating,
  CAST(CASE WHEN CAST(timestamp AS BIGINT) > 100000000000
            THEN CAST(timestamp AS BIGINT)/1000 ELSE CAST(timestamp AS BIGINT) END AS BIGINT) AS ts,
  -- 원본 컬럼에서 키에 겹치는 것만 제외하고 나머지는 보존
  * EXCLUDE (user_id, parent_asin, rating, timestamp)
FROM reviews_src;
""")

# 4) 조인 (키 4개: user_id, parent_asin, rating, ts)
if not ONLY_META: con.execute("""
CREATE OR REPLACE TABLE joined AS
SELECT r.*
FROM reviews_norm r
JOIN pure_norm p
USING (user_id, parent_asin, rating, ts);
""")

# 5) 저장
if not ONLY_META:
    con.execute(f"COPY joined TO '{OUT_PARQUET}' (FORMAT PARQUET);")
    print("Saved:", OUT_PARQUET)
    rows = con.execute("SELECT COUNT(*) FROM joined;").fetchone()[0]
    print(f"rows = {rows:,}")


PURE_IDS_PATH = f"data/raw/{CATEGORY}.csv.gz"            # CSV: pure ids
REVIEWS_PATH  = f"data/raw/meta_{CATEGORY}.jsonl.gz"     # JSONL: item metadata

OUT_PARQUET   = f"data/handled/meta_{DATASET}.parquet"


con = connect()

# 1) pure (CSV) 읽기
con.execute(f"""
CREATE OR REPLACE VIEW pure_src AS
SELECT * FROM read_csv_auto('{PURE_IDS_PATH}', sample_size=-1, ignore_errors=true);
""")

# 2) reviews (JSONL) 읽기
con.execute(f"""
CREATE OR REPLACE VIEW reviews_src AS
SELECT * FROM read_json_auto('{REVIEWS_PATH}', sample_size=-1, ignore_errors=true);
""")


con.execute("""
CREATE OR REPLACE TABLE joined AS
SELECT r.*
FROM reviews_src r
WHERE r.parent_asin IN (SELECT DISTINCT CAST(parent_asin AS VARCHAR) FROM pure_src);
""")

# 5) 저장
con.execute(f"COPY joined TO '{OUT_PARQUET}' (FORMAT PARQUET);")
print("Saved:", OUT_PARQUET)

# (선택) 행수/샘플 확인
rows = con.execute("SELECT COUNT(*) FROM joined;").fetchone()[0]
print(f"rows = {rows:,}")

