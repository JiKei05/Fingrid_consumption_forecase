import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
DATA_START = "2021-01-01"
DATA_END = "2024-12-31"
TRAIN_START = "2021-01-01"
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2024-12-31"


def _load_consumption():
    cons = pd.read_csv(DATA_DIR / "consumption.csv", sep=";", parse_dates=["startTime", "endTime"])
    cons["consumption"] = cons["Electricity consumption in Finland"]
    cons = cons[["startTime", "consumption"]].rename(columns={"startTime": "datetime"})
    cons["datetime"] = pd.to_datetime(cons["datetime"])
    if cons["datetime"].dt.tz is not None:
        cons["datetime"] = cons["datetime"].dt.tz_localize(None)

    fc = pd.read_csv(DATA_DIR / "forecast.csv", sep=";", parse_dates=["startTime", "endTime"])
    fc["forecast"] = fc["Electricity consumption forecast - updated every 15 minutes"]
    fc = fc[["startTime", "forecast"]].rename(columns={"startTime": "datetime"})
    fc["datetime"] = pd.to_datetime(fc["datetime"])
    if fc["datetime"].dt.tz is not None:
        fc["datetime"] = fc["datetime"].dt.tz_localize(None)
    fc = fc.set_index("datetime").resample("h").mean().reset_index()

    merged = pd.merge(cons, fc, on="datetime", how="inner").sort_values("datetime")
    merged = merged[(merged["datetime"] >= DATA_START) & (merged["datetime"] <= DATA_END)]
    merged["date"] = merged["datetime"].dt.date
    daily = merged.groupby("date").agg({"consumption": "sum", "forecast": "sum"}).reset_index()
    daily["datetime"] = pd.to_datetime(daily["date"])
    daily = daily[daily["forecast"] > 0]
    return daily[["datetime", "consumption", "forecast"]]


def _load_weather():
    w = pd.read_csv(DATA_DIR / "weather_daily.csv", parse_dates=["date"])
    w["datetime"] = pd.to_datetime(w["date"])
    pop_path = DATA_DIR / "population.csv"
    map_path = DATA_DIR / "postal_station_mapping.csv"
    if pop_path.exists() and map_path.exists():
        pop = pd.read_csv(pop_path, encoding="latin-1", skiprows=1)
        pop["postal_code"] = pop["Postal code area"].astype(str).str.extract(r"^(\d{5})")
        pop = pop[pop["Information"] == "Inhabitants, total (HE)"].copy()
        pop["population"] = pd.to_numeric(pop["2024"], errors="coerce").fillna(0)
        pop = pop[["postal_code", "population"]].dropna()
        pop["postal_code"] = pop["postal_code"].astype(str)
        m = pd.read_csv(map_path)
        m["postal_code"] = m["postal_code"].astype(str)
        pop = pop.merge(m, on="postal_code", how="left")
        station_pop = pop.groupby("weather_station")["population"].sum().reset_index()
        w = w.merge(station_pop, left_on="station", right_on="weather_station", how="left")
        w["population"] = w["population"].fillna(0)
        daily = w.groupby("date").apply(
            lambda g: np.average(g["avg_temperature_c"], weights=g["population"])
        ).reset_index(name="temperature")
    else:
        daily = w.groupby("date")["avg_temperature_c"].mean().reset_index()
        daily = daily.rename(columns={"avg_temperature_c": "temperature"})
    daily["datetime"] = pd.to_datetime(daily["date"])
    return daily[["datetime", "temperature"]]


def _load_buildings():
    b = pd.read_csv(DATA_DIR / "buildings.csv", encoding="latin-1", skiprows=1)
    b["postal_code"] = b["Postal code area"].astype(str).str.extract(r"^(\d{5})")
    tot = b[b["Information"] == "Buildings, total (RA)"].copy()
    tot["buildings_total"] = pd.to_numeric(tot["2024"], errors="coerce")
    area = b[b["Information"] == "Average floor area per dwelling (RA)"].copy()
    area["avg_floor_area"] = pd.to_numeric(area["2024"], errors="coerce")
    m = tot[["postal_code", "buildings_total"]].merge(
        area[["postal_code", "avg_floor_area"]], on="postal_code", how="outer"
    )
    return m.dropna()


def load_all(include_buildings=False):
    consumption = _load_consumption()
    weather = _load_weather()
    df = pd.merge(consumption, weather, on="datetime", how="inner")
    df["hdd"] = np.maximum(0, 17 - df["temperature"])
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["day_of_year"] = df["datetime"].dt.dayofyear
    if include_buildings:
        b = _load_buildings()
        tb, af = b["buildings_total"].sum(), b["avg_floor_area"].mean()
        df["total_buildings"] = tb
        df["avg_floor_area"] = af
        df["heating_demand_index"] = df["hdd"] * tb
    return df.sort_values("datetime").reset_index(drop=True)
