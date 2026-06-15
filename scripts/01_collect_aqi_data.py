import requests
import pandas as pd
import time
import os
import datetime
from datetime import timezone
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAQ_API_KEY")
if not API_KEY:
    raise ValueError("OPENAQ_API_KEY not found.")

BASE_URL = "https://api.openaq.org/v3"
HEADERS  = {"X-API-Key": API_KEY}
# From https://api.openaq.org/v3/countries — India's numeric ID
INDIA_OPENAQ_ID = 9

CITY_BOUNDS = {
    "Delhi":     (28.40, 28.88, 76.84, 77.35),
    "Mumbai":    (18.89, 19.27, 72.77, 73.00),
    "Kolkata":   (22.45, 22.65, 88.25, 88.45),
    "Chennai":   (12.90, 13.20, 80.15, 80.35),
    "Bengaluru": (12.85, 13.10, 77.45, 77.75),
    "Hyderabad": (17.30, 17.55, 78.35, 78.60),
    "Ahmedabad": (22.95, 23.10, 72.52, 72.68),
    "Lucknow":   (26.78, 26.95, 80.85, 81.05),
    "Kanpur":    (26.38, 26.55, 80.25, 80.45),
    "Patna":     (25.55, 25.70, 85.10, 85.25),
}

POLLUTANTS   = ["pm25", "pm10", "no2", "so2", "co", "o3"]
MAX_STATIONS = 15
TIMEOUT      = 15
OUTPUT_DIR   = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def safe_get(url, params=None):
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=TIMEOUT)
        if resp.status_code == 429:
            print("    Rate limited — waiting 60s...")
            time.sleep(60)
            resp = requests.get(url, headers=HEADERS, params=params, timeout=TIMEOUT)
        if resp.status_code != 200:
            print(f"    HTTP {resp.status_code} at {url}")
            return None
        return resp
    except Exception as e:
        print(f"    Request error: {e}")
        return None


def get_locations_for_city(city):
    lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[city]
    all_locs = []
    page = 1

    while True:
        resp = safe_get(f"{BASE_URL}/locations", params={
            "countries_id": INDIA_OPENAQ_ID,
            "limit": 100,
            "page": page,
        })
        if resp is None:
            break

        data    = resp.json()
        results = data.get("results", [])
        if not results:
            break

        for loc in results:
            coords = loc.get("coordinates") or {}
            lat = coords.get("latitude")
            lon = coords.get("longitude")
            if lat and lon and lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                if loc.get("datetimeLast"):
                    all_locs.append(loc)

        found = data.get("meta", {}).get("found", 0)
        found = int(found) if str(found).isdigit() else 9999
        if page * 100 >= found:
            break
        page += 1
        time.sleep(0.3)

    all_locs = sorted(
        all_locs,
        key=lambda x: (x.get("datetimeLast") or {}).get("utc", ""),
        reverse=True
    )[:MAX_STATIONS]

    print(f"[{city}] Using {len(all_locs)} most recently active stations")
    return all_locs


def collect_city_data(city):
    locations = get_locations_for_city(city)
    records   = []

    for loc in locations:
        loc_id   = loc["id"]
        loc_name = loc.get("name", "Unknown")
        coords   = loc.get("coordinates") or {}
        lat      = coords.get("latitude")
        lon      = coords.get("longitude")

        sensor_map = {}
        for s in loc.get("sensors", []):
            param = s.get("parameter", {})
            sensor_map[s["id"]] = {
                "name":  param.get("name", ""),
                "units": param.get("units", ""),
            }

        print(f"  -> {loc_name} (id={loc_id})")

        resp = safe_get(f"{BASE_URL}/locations/{loc_id}/latest")
        if resp is None:
            continue

        latest = resp.json().get("results", [])

        for reading in latest:
            sensor_id = reading.get("sensorsId")

            sensor_info = sensor_map.get(sensor_id, {})
            param_name  = sensor_info.get("name", "")

            if param_name not in POLLUTANTS:
                continue

            dt = reading.get("datetime", {})
            records.append({
                "city":            city,
                "station_name":    loc_name,
                "location_id":     loc_id,
                "sensor_id":       sensor_id,
                "latitude":        lat,
                "longitude":       lon,
                "pollutant":       param_name,
                "value":           reading.get("value"),
                "unit":            sensor_info.get("units", ""),
                "timestamp_utc":   dt.get("utc", ""),
                "timestamp_local": dt.get("local", ""),
            })

        time.sleep(0.4)

    df = pd.DataFrame(records)
    print(f"  [{city}] Collected {len(df)} records")
    return df


def main():
    all_data = []

    for city in CITY_BOUNDS:
        print(f"\nProcessing: {city}")
        try:
            df = collect_city_data(city)
            if not df.empty:
                all_data.append(df)
                fname = city.lower().replace(" ", "_")
                df.to_csv(f"{OUTPUT_DIR}/{fname}_aqi_raw.csv", index=False)
                print(f"  Saved {fname}_aqi_raw.csv")
            else:
                print(f"  [!] No records for {city} — stations may have no recent data")
        except Exception as e:
            print(f"  ERROR for {city}: {e}")
        time.sleep(0.5)

    if not all_data:
        print("\nNo data collected. Check https://status.openaq.org")
        return

    combined = pd.concat(all_data, ignore_index=True)
    combined.to_csv(f"{OUTPUT_DIR}/india_aqi_raw_combined.csv", index=False)
    print(f"\nDone! Total records: {len(combined)}")
    print(f"Saved to: {OUTPUT_DIR}/india_aqi_raw_combined.csv")


if __name__ == "__main__":
    main()