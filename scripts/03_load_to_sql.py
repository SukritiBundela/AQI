import pandas as pd
import sqlite3
import os
import sys
from dotenv import load_dotenv
load_dotenv() 

USE_SQLITE = True
PROCESSED_PATH = "data/processed/india_aqi_processed.csv"
SQLITE_DB = "data/processed/aqi_india.db"
 
 
def get_connection():
    if USE_SQLITE:
        os.makedirs(os.path.dirname(SQLITE_DB), exist_ok=True)
        print(f"Using SQLite: {SQLITE_DB}")
        conn = sqlite3.connect(SQLITE_DB)
        conn.execute("PRAGMA journal_mode=WAL")   
        return conn
    else:
        import psycopg2
        pg = {                        
            "host":     os.getenv("PG_HOST", "localhost"),
            "port":     int(os.getenv("PG_PORT", 5432)),
            "dbname":   os.getenv("PG_DB", "aqi_india"),
            "user":     os.getenv("PG_USER", "postgres"),
            "password": os.getenv("PG_PASSWORD", ""),
        }
        return psycopg2.connect(**pg)
 
 
def load_data(conn):
    
    df = pd.read_csv(PROCESSED_PATH)
    print(f"Loaded {len(df)} rows from processed CSV")
    print(f"CSV columns: {list(df.columns)}")
 
    df.rename(columns={
        "city":        "city_name",
        "location_id": "station_id",
        "date":        "record_date",
    }, inplace=True)
 
    df.insert(0, "record_id", range(1, len(df) + 1))

    wanted_cols = [
        "record_id",
        "station_id",
        "station_name",
        "city_name",
        "record_date",
        "month",
        "year",
        "season",
        "latitude",
        "longitude",
        "pm25",
        "pm10",
        "no2",
        "so2",
        "co",
        "o3",
        "aqi_pm25",
        "aqi_pm10",
        "aqi_no2",
        "aqi_so2",
        "aqi_o3",
        "aqi_co",
        "aqi_overall",
        "aqi_category",
        "health_advisory",
        "risk_score",
        "city_tier",
    ]
 
    cols_to_insert = [c for c in wanted_cols if c in df.columns]
    missing = [c for c in wanted_cols if c not in df.columns]
    if missing:
        print(f"  Note: these expected columns were not found and will be skipped: {missing}")
 
    df_out = df[cols_to_insert]
 
    df_out.to_sql("aqi_daily", conn, if_exists="replace", index=False)
    print(f" Inserted {len(df_out)} rows into 'aqi_daily' table")
 
    if USE_SQLITE:
        cursor = conn.cursor()
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_city     ON aqi_daily (city_name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_date     ON aqi_daily (record_date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_category ON aqi_daily (aqi_category)")
        conn.commit()
        print("  Indexes created on city_name, record_date, aqi_category")
 
    return df_out
 
 
def verify(conn):
    cursor = conn.cursor()
 
    cursor.execute("SELECT COUNT(*) FROM aqi_daily")
    total = cursor.fetchone()[0]
 
    cursor.execute("""
        SELECT city_name, COUNT(*) as cnt, ROUND(AVG(aqi_overall), 1) as avg_aqi
        FROM aqi_daily
        GROUP BY city_name
        ORDER BY avg_aqi DESC
    """)
    city_summary = cursor.fetchall()
 
    cursor.execute("""
        SELECT aqi_category, COUNT(*) as cnt
        FROM aqi_daily
        GROUP BY aqi_category
        ORDER BY cnt DESC
    """)
    cat_summary = cursor.fetchall()
 
    print(f"\n── Verification ──────────────────────────────")
    print(f"  Total records : {total}")
    print(f"\n  City Summary (sorted by avg AQI):")
    print(f"  {'City':<15} {'Records':>8} {'Avg AQI':>10}")
    print(f"  {'-'*35}")
    for city, cnt, avg in city_summary:
        print(f"  {city:<15} {cnt:>8} {avg:>10}")
 
    print(f"\n  AQI Category Breakdown:")
    for cat, cnt in cat_summary:
        print(f"    {cat:<15}: {cnt}")
    print(f"──────────────────────────────────────────────")
 
 
def main():
    if not os.path.exists(PROCESSED_PATH):
        print(f"ERROR: Processed data not found at '{PROCESSED_PATH}'")
        print("Run 02_clean_transform.py first.")
        sys.exit(1)
 
    conn = get_connection()
    try:
        load_data(conn)
        verify(conn)
    finally:
        conn.close()
 
    print(f"\n Done! Database saved to: {SQLITE_DB}")
    print("   Ready for SQL analysis and Power BI / Tableau connection.")
 
 
if __name__ == "__main__":
    main()