--  SCHEMA 

CREATE TABLE IF NOT EXISTS aqi_daily (
    record_id       INTEGER PRIMARY KEY,
    station_id      INTEGER,
    station_name    TEXT,
    city_name       TEXT,
    record_date     TEXT,
    month           INTEGER,
    year            INTEGER,
    season          TEXT,
    latitude        REAL,
    longitude       REAL,

    pm25            REAL,
    pm10            REAL,
    no2             REAL,
    so2             REAL,
    co              REAL,
    o3              REAL,

    aqi_pm25        REAL,
    aqi_pm10        REAL,
    aqi_no2         REAL,
    aqi_so2         REAL,
    aqi_o3          REAL,
    aqi_co          REAL,
    aqi_overall     REAL,
    aqi_category    TEXT,
    health_advisory TEXT,
    risk_score      INTEGER,
    city_tier       TEXT
);

CREATE INDEX IF NOT EXISTS idx_city_date  ON aqi_daily(city_name, record_date);
CREATE INDEX IF NOT EXISTS idx_category   ON aqi_daily(aqi_category);
CREATE INDEX IF NOT EXISTS idx_year_month ON aqi_daily(year, month);


-- ANALYTICAL QUERIES 

-- Q1: Average AQI by city — all time
SELECT
    city_name,
    city_tier,
    ROUND(AVG(aqi_overall), 1)      AS avg_aqi,
    ROUND(AVG(pm25), 1)             AS avg_pm25,
    ROUND(AVG(pm10), 1)             AS avg_pm10,
    ROUND(MAX(aqi_overall), 1)      AS max_aqi,
    COUNT(DISTINCT record_date)     AS days_monitored,
    ROUND(100.0 * SUM(CASE WHEN aqi_category IN ('Poor','Very Poor','Severe')
                      THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_unhealthy_days
FROM aqi_daily
GROUP BY city_name, city_tier
ORDER BY avg_aqi DESC;


-- Q2: Month-wise AQI trend by city (line chart)
SELECT
    city_name,
    year,
    month,
    season,
    ROUND(AVG(aqi_overall), 1)  AS avg_aqi,
    ROUND(AVG(pm25), 1)         AS avg_pm25,
    ROUND(AVG(pm10), 1)         AS avg_pm10,
    ROUND(AVG(no2), 1)          AS avg_no2
FROM aqi_daily
GROUP BY city_name, year, month, season
ORDER BY city_name, year, month;


-- Q3: Season-wise pollution comparison (grouped bar chart)
SELECT
    season,
    city_tier,
    ROUND(AVG(pm25), 1)         AS avg_pm25,
    ROUND(AVG(pm10), 1)         AS avg_pm10,
    ROUND(AVG(no2), 1)          AS avg_no2,
    ROUND(AVG(so2), 1)          AS avg_so2,
    ROUND(AVG(aqi_overall), 1)  AS avg_aqi,
    COUNT(*)                    AS record_count
FROM aqi_daily
GROUP BY season, city_tier
ORDER BY
    CASE season
        WHEN 'Winter'       THEN 1
        WHEN 'Spring'       THEN 2
        WHEN 'Monsoon'      THEN 3
        WHEN 'Post-Monsoon' THEN 4
    END,
    city_tier;


-- Q4: AQI category % per city
SELECT
    city_name,
    aqi_category,
    COUNT(*)                                AS day_count,
    ROUND(100.0 * COUNT(*) /
          SUM(COUNT(*)) OVER (PARTITION BY city_name), 1) AS pct
FROM aqi_daily
GROUP BY city_name, aqi_category
ORDER BY city_name,
    CASE aqi_category
        WHEN 'Good'         THEN 1
        WHEN 'Satisfactory' THEN 2
        WHEN 'Moderate'     THEN 3
        WHEN 'Poor'         THEN 4
        WHEN 'Very Poor'    THEN 5
        WHEN 'Severe'       THEN 6
    END;


-- Q5: Worst 10 pollution days on record
SELECT
    city_name,
    station_name,
    record_date,
    season,
    ROUND(aqi_overall, 1)   AS aqi,
    aqi_category,
    ROUND(pm25, 1)          AS pm25,
    ROUND(pm10, 1)          AS pm10,
    ROUND(no2, 1)           AS no2,
    health_advisory
FROM aqi_daily
ORDER BY aqi_overall DESC
LIMIT 10;


-- Q6: Year-wise city pollution trend
SELECT
    city_name,
    year,
    COUNT(DISTINCT record_date)             AS days_monitored,
    ROUND(AVG(pm25), 1)                     AS avg_pm25,
    ROUND(AVG(pm10), 1)                     AS avg_pm10,
    ROUND(AVG(aqi_overall), 1)              AS avg_aqi,
    ROUND(100.0 * SUM(
        CASE WHEN aqi_category IN ('Poor','Very Poor','Severe')
             THEN 1 ELSE 0 END
    ) / COUNT(*), 1)                        AS pct_poor_days,
    ROUND(100.0 * SUM(
        CASE WHEN aqi_category = 'Good' THEN 1 ELSE 0 END
    ) / COUNT(*), 1)                        AS pct_good_days
FROM aqi_daily
GROUP BY city_name, year
ORDER BY city_name, year;


-- Q7: National summary KPIs
SELECT
    ROUND(AVG(aqi_overall), 1)      AS national_avg_aqi,
    ROUND(AVG(pm25), 1)             AS national_avg_pm25,
    ROUND(AVG(pm10), 1)             AS national_avg_pm10,
    SUM(CASE WHEN aqi_category = 'Severe'
             THEN 1 ELSE 0 END)     AS total_severe_days,
    SUM(CASE WHEN aqi_category = 'Good'
             THEN 1 ELSE 0 END)     AS total_good_days,
    COUNT(DISTINCT city_name)       AS cities_monitored,
    COUNT(DISTINCT station_name)    AS stations_monitored,
    MIN(record_date)                AS data_from,
    MAX(record_date)                AS data_to
FROM aqi_daily;


-- Q8: Best vs worst city head-to-head
SELECT * FROM (
    SELECT 'Most Polluted' AS label, city_name,
           ROUND(AVG(aqi_overall), 1) AS avg_aqi
    FROM aqi_daily GROUP BY city_name ORDER BY avg_aqi DESC LIMIT 1
)
UNION ALL
SELECT * FROM (
    SELECT 'Cleanest' AS label, city_name,
           ROUND(AVG(aqi_overall), 1) AS avg_aqi
    FROM aqi_daily GROUP BY city_name ORDER BY avg_aqi ASC LIMIT 1
);