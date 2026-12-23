"""Air Quality in Indian Cities: Data Visualization project. Run: streamlit run app.py"""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Air quality in Indian cities", layout="wide")
BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
COLORS = dict(zip(BUCKETS, ["#2e7d32", "#9ccc65", "#fdd835", "#fb8c00", "#e53935", "#7f1d1d"]))
POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]

DATA = Path(__file__).parent / "data"

@st.cache_data
def load(name, **kwargs):
    return pd.read_csv(DATA / name, **kwargs)

@st.cache_data
def station_summary(y0, y1):
    """Data connection: join station readings with station details."""
    days = load("station_day.csv", usecols=["StationId", "Date", "AQI"], parse_dates=["Date"])
    days = days[days.Date.dt.year.between(y0, y1)].drop(columns="Date")
    with sqlite3.connect(":memory:") as con:
        days.to_sql("readings", con, index=False)
        load("stations.csv").to_sql("stations", con, index=False)
        return pd.read_sql("""SELECT s.City, s.State, s.StationName,
            ROUND(AVG(r.AQI),1) AS avg_aqi, COUNT(r.AQI) AS days
            FROM readings r JOIN stations s ON r.StationId = s.StationId
            WHERE r.AQI IS NOT NULL
            GROUP BY r.StationId ORDER BY avg_aqi DESC""", con)

@st.cache_data
def hourly_profile():
    h = load("city_hour.csv", usecols=["City", "Datetime", "AQI"], parse_dates=["Datetime"])
    h["Year"], h["Hour"] = h.Datetime.dt.year, h.Datetime.dt.hour
    return h.groupby(["City", "Year", "Hour"]).AQI.agg(["sum", "count"]).reset_index()

@st.cache_data
def preprocess(raw):
    """Experiment 2: clean and transform."""
    df = raw.drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).copy()
    cols = POLLUTANTS + ["AQI"]
    # Fill only short gaps (up to 7 days) within each city
    df[cols] = df.groupby("City")[cols].transform(
        lambda s: s.interpolate(limit=7, limit_area="inside"))
    df = df.dropna(subset=["AQI"])
    df["Year"] = df.Date.dt.year
    df["Month"] = df.Date.dt.month
    df["Season"] = df.Month.map(lambda m: "Winter" if m in (12, 1, 2) else
                                "Summer" if m in (3, 4, 5) else
                                "Monsoon" if m in (6, 7, 8, 9) else "Post-monsoon")
    df["AQI_Bucket"] = pd.cut(df.AQI, [-1, 50, 100, 200, 300, 400, np.inf], labels=BUCKETS).astype(str)
    return df

st.title("Air quality in Indian cities, 2015 to 2020")
missing_files = [f for f in ["city_day.csv", "city_hour.csv", "station_day.csv", "stations.csv"]
                 if not (DATA / f).exists()]
if missing_files:
    st.error(f"Add these files to {DATA}: {', '.join(missing_files)}")
    st.stop()
raw = load("city_day.csv", parse_dates=["Date"])
data = preprocess(raw)

# Sidebar filters
all_cities = sorted(data.City.unique())
default = [c for c in ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Hyderabad"] if c in all_cities]
cities = st.sidebar.multiselect("Cities", all_cities, default or all_cities[:5])
y0, y1 = int(data.Year.min()), int(data.Year.max())
years = st.sidebar.slider("Years", y0, y1, (y0, y1)) if y0 < y1 else (y0, y1)
pollutant = st.sidebar.selectbox("Pollutant", POLLUTANTS)
df = data[data.City.isin(cities) & data.Year.between(*years)]
if df.empty:
    st.warning("No data for this selection. Add a city or widen the years.")
    st.stop()

t1, t2, t3, t4, t5 = st.tabs(["1. Explore", "2. Prepare", "3. Analyse", "4. Dashboard", "5. Story"])

def show(fig):
    st.plotly_chart(fig, use_container_width=True)

with t1:
    st.dataframe(df.head())
    st.dataframe(df[POLLUTANTS + ["AQI"]].describe().round(1))
    a, b = st.columns(2)
    with a:
        show(px.histogram(df, x="AQI", nbins=60, title="Distribution of daily AQI"))
    with b:
        show(px.box(df, x="City", y="AQI", title="AQI spread by city"))
    monthly = df.groupby(["City", pd.Grouper(key="Date", freq="MS")]).AQI.mean().reset_index()
    show(px.line(monthly, x="Date", y="AQI", color="City", title="Monthly average AQI"))
    show(px.scatter(df, x=pollutant, y="AQI", color="City", opacity=0.4,
                    title=f"{pollutant} against AQI"))

    h = hourly_profile()
    h = h[h.City.isin(cities) & h.Year.between(*years)]
    h = h.groupby(["City", "Hour"])[["sum", "count"]].sum().reset_index()
    h["AQI"] = h["sum"] / h["count"]
    show(px.line(h, x="Hour", y="AQI", color="City", markers=True,
                 title="Average AQI by hour of day"))

with t2:
    st.write(f"Rows before cleaning: {len(raw):,}. Rows after cleaning: {len(data):,}.")
    missing = (raw[POLLUTANTS + ["AQI"]].isna().mean() * 100).round(1).reset_index()
    missing.columns = ["Column", "Missing %"]
    show(px.bar(missing, x="Column", y="Missing %", title="Missing values in the raw data"))
    st.markdown("Steps: removed duplicates, filled gaps of up to 7 days per city, dropped days "
                "still lacking AQI, added year, month and season, and recalculated AQI category.")
    st.download_button("Download cleaned data", data.to_csv(index=False), "city_day_clean.csv")

with t3:
    with sqlite3.connect(":memory:") as con:  # data connection
        df.drop(columns="Date").to_sql("air", con, index=False)
        summary = pd.read_sql("""SELECT City, ROUND(AVG(AQI),1) AS avg_aqi,
            MAX(AQI) AS max_aqi, COUNT(*) AS days FROM air
            GROUP BY City ORDER BY avg_aqi DESC""", con)
    st.dataframe(summary, hide_index=True)
    counts = df.groupby(["City", "AQI_Bucket"]).size().reset_index(name="Days")
    show(px.bar(counts, x="City", y="Days", color="AQI_Bucket", color_discrete_map=COLORS,
                category_orders={"AQI_Bucket": BUCKETS}, title="Days in each AQI category"))
    season = df.groupby(["Season", "City"]).AQI.mean().reset_index()
    show(px.bar(season, x="Season", y="AQI", color="City", barmode="group",
                title="Seasonal comparison"))
    show(px.imshow(df[POLLUTANTS + ["AQI"]].corr(), text_auto=".2f", zmin=-1, zmax=1,
                   color_continuous_scale="RdBu_r", title="Correlation between pollutants"))

    st.subheader("Stations within the selected cities")
    stations = station_summary(*years)
    stations = stations[stations.City.isin(cities)]
    st.dataframe(stations, hide_index=True)
    if not stations.empty:
        show(px.treemap(stations, path=["State", "City", "StationName"], values="days",
                        color="avg_aqi", color_continuous_scale="YlOrRd",
                        title="State, city and station (size: days recorded, colour: average AQI)"))

    # Relational view: cities linked when their monthly AQI moves together
    wide = df.pivot_table(index=df.Date.dt.to_period("M"), columns="City", values="AQI")
    corr = wide.corr(min_periods=12)
    cut = st.slider("Link cities with correlation above", 0.0, 0.95, 0.6, 0.05)
    names = list(corr.columns)
    ang = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
    pos = {n: (np.cos(a), np.sin(a)) for n, a in zip(names, ang)}
    net = go.Figure()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = corr.loc[a, b]
            if r > cut:
                net.add_scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                line=dict(width=1 + 6 * (r - cut), color="#90a4ae"), hoverinfo="skip")
    net.add_scatter(x=[pos[n][0] for n in names], y=[pos[n][1] for n in names], text=names,
                    mode="markers+text", textposition="top center",
                    marker=dict(size=18, color="#1565c0"))
    net.update_layout(title="City network", showlegend=False, height=550,
                      xaxis_visible=False, yaxis_visible=False)
    show(net)

with t4:
    avg = df.groupby("City").AQI.mean().sort_values()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Average AQI", f"{df.AQI.mean():.0f}")
    k2.metric("Most polluted", avg.index[-1])
    k3.metric("Cleanest", avg.index[0])
    k4.metric("Days rated Poor or worse", f"{(df.AQI > 200).mean():.0%}")
    a, b = st.columns(2)
    with a:
        show(px.bar(avg.reset_index(), x="AQI", y="City", orientation="h", title="City ranking"))
    with b:
        show(px.pie(df, names="AQI_Bucket", hole=0.5, color="AQI_Bucket",
                    color_discrete_map=COLORS, title="Share of days by category"))
    heat = df.pivot_table(index="City", columns="Month", values=pollutant)
    show(px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd",
                   title=f"{pollutant} by city and month"))
    worst_month = df.groupby("Month").AQI.mean().idxmax()
    st.success(f"Decision support: give priority to {avg.index[-1]}, and prepare measures before "
               f"{pd.Timestamp(2000, worst_month, 1):%B}, the worst month in this selection.")

with t5:
    anim = df.groupby(["Year", "Month", "City"]).AQI.mean().reset_index()
    anim["Period"] = anim.Year.astype(str) + "-" + anim.Month.astype(str).str.zfill(2)
    anim = anim.sort_values("Period")
    show(px.bar(anim, x="City", y="AQI", color="City", animation_frame="Period",
                category_orders={"City": cities}, range_y=[0, anim.AQI.max() * 1.1],
                title="Press play to watch AQI change month by month"))
    st.subheader("The story: what happened during the 2020 lockdown?")
    st.write("India's national lockdown began on 25 March 2020. Comparing April to June of 2019 "
             "and 2020 holds the season constant. This section ignores the year filter.")
    lock = data[data.City.isin(cities) & data.Month.isin([4, 5, 6]) & data.Year.isin([2019, 2020])]
    comp = lock.groupby(["City", "Year"]).AQI.mean().unstack().dropna()
    if {2019, 2020} <= set(comp.columns) and len(comp):
        long = comp.reset_index().melt("City", var_name="Year", value_name="AQI")
        long["Year"] = long.Year.astype(str)
        show(px.bar(long, x="City", y="AQI", color="Year", barmode="group"))
        change = (comp[2020] / comp[2019] - 1) * 100
        for city, c in change.sort_values().items():
            st.write(f"{city}: average AQI {'fell' if c < 0 else 'rose'} by {abs(c):.0f}%.")
        st.caption("Weather also affects AQI, so this shows a change, not proof of its cause.")
    else:
        st.info("The selected cities lack data for both periods.")