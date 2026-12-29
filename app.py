import warnings
from datetime import datetime, timedelta

import meteostat as ms
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
import streamlit as st

warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Weather Intelligence Dashboard",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main {
        background-color: #f8fafc;
    }
    .stMetric {
        background-color: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 15px;
    }
    h1, h2, h3 {
        color: #1e293b;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🌤️ Weather Intelligence")
st.sidebar.markdown("Multi-city weather analysis dashboard")

CITY_COORDS = {
    "New York": (40.7128, -74.0060),
    "London": (51.5074, -0.1278),
    "Tokyo": (35.6762, 139.6503),
    "Mumbai": (19.0760, 72.8777),
    "Sydney": (-33.8688, 151.2093),
}

COLORS = {
    "New York": "#3b82f6",
    "London": "#f59e0b",
    "Tokyo": "#10b981",
    "Mumbai": "#ef4444",
    "Sydney": "#8b5cf6",
}

selected_cities = st.sidebar.multiselect(
    "Select Cities",
    options=list(CITY_COORDS.keys()),
    default=["New York", "London", "Tokyo", "Mumbai"],
)

years = st.sidebar.slider("Years of data", 1, 5, 3)

st.sidebar.markdown("---")
st.sidebar.info("Data source: Meteostat (public weather data)")

if not selected_cities:
    st.warning("Please select at least one city from the sidebar.")
    st.stop()


# ============================================================
# DATA LOADING (with caching)
# ============================================================
def _fetch_city_daily(lat: float, lon: float, start_date, end_date) -> pd.DataFrame | None:
    point = ms.Point(lat, lon)
    targets = [point]
    try:
        stations = ms.stations.nearby(point, limit=3)
        if stations is not None and not stations.empty:
            targets = [stations.index[0], point]
    except Exception:
        pass

    for target in targets:
        try:
            ts = ms.daily(target, start_date, end_date)
            if ts is None:
                continue
            data = ts.fetch()
            if data is not None and not data.empty:
                return data
        except Exception:
            continue
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_data(city_names: tuple[str, ...], years_count: int) -> pd.DataFrame:
    end = datetime.now()
    start = end - timedelta(days=years_count * 365)
    start_date = start.date()
    end_date = end.date()

    all_data = []
    for city_name in city_names:
        lat, lon = CITY_COORDS[city_name]
        data = _fetch_city_daily(lat, lon, start_date, end_date)
        if data is None or data.empty:
            continue

        df_city = data.copy()
        if isinstance(df_city.index, pd.MultiIndex):
            df_city = df_city.reset_index()
        else:
            df_city = df_city.reset_index()

        # Normalize date column name
        for candidate in ("time", "date", "index", "level_0"):
            if candidate in df_city.columns and candidate != "city":
                df_city = df_city.rename(columns={candidate: "date"})
                break

        # Normalize Meteostat v1/v2 column names
        rename_map = {
            "tavg": "temp_avg",
            "temp": "temp_avg",
            "tmin": "temp_min",
            "tmax": "temp_max",
            "prcp": "precipitation",
            "wspd": "wind_speed",
            "pres": "pressure",
        }
        for src, dst in rename_map.items():
            if src in df_city.columns and dst not in df_city.columns:
                df_city = df_city.rename(columns={src: dst})

        if "temp_avg" not in df_city.columns:
            if "temp_min" in df_city.columns and "temp_max" in df_city.columns:
                df_city["temp_avg"] = (df_city["temp_min"] + df_city["temp_max"]) / 2
            else:
                continue

        df_city["city"] = city_name
        all_data.append(df_city)

    if not all_data:
        return pd.DataFrame()

    df = pd.concat(all_data, ignore_index=True)

    keep_cols = [
        "date",
        "city",
        "temp_avg",
        "temp_min",
        "temp_max",
        "precipitation",
        "wind_speed",
        "pressure",
    ]
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "city", "temp_avg"])

    if "precipitation" not in df.columns:
        df["precipitation"] = 0.0
    else:
        df["precipitation"] = pd.to_numeric(df["precipitation"], errors="coerce").fillna(0.0)

    for col in ("temp_avg", "temp_min", "temp_max", "wind_speed", "pressure"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            medians = df.groupby("city")[col].transform("median")
            df[col] = df[col].fillna(medians)

    if "temp_min" not in df.columns:
        df["temp_min"] = df["temp_avg"]
    if "temp_max" not in df.columns:
        df["temp_max"] = df["temp_avg"]
    if "wind_speed" not in df.columns:
        df["wind_speed"] = 0.0

    df = df.dropna(subset=["temp_avg"])
    if df.empty:
        return pd.DataFrame()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["temp_range"] = df["temp_max"] - df["temp_min"]

    # Anomaly detection without groupby.apply dropping 'city'
    df["is_anomaly"] = False
    for city_name, idx in df.groupby("city").groups.items():
        if len(idx) >= 30:
            model = IsolationForest(contamination=0.03, random_state=42)
            preds = model.fit_predict(df.loc[idx, ["temp_avg"]])
            df.loc[idx, "is_anomaly"] = preds == -1

    df["city"] = df["city"].astype(str)
    return df.sort_values(["city", "date"]).reset_index(drop=True)


with st.spinner("Fetching and cleaning weather data..."):
    df = load_data(tuple(selected_cities), years)

if df.empty or "city" not in df.columns:
    st.error("No data could be loaded. Please try different cities or check your connection.")
    st.stop()

# ============================================================
# HEADER + KPI CARDS
# ============================================================
st.title("Weather Intelligence Dashboard")
st.markdown(
    f"**Analyzing {df['city'].nunique()} cities • Last {years} years • {len(df):,} daily records**"
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Temperature", f"{df['temp_avg'].mean():.1f} °C")
col2.metric("Total Precipitation", f"{df['precipitation'].sum():,.0f} mm")
col3.metric("Temperature Anomalies", f"{int(df['is_anomaly'].sum())}")
col4.metric("Avg Wind Speed", f"{df['wind_speed'].mean():.1f} km/h")

st.markdown("---")

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📈 Temperature Trends",
        "🚨 Anomaly Detection",
        "🌧️ Precipitation",
        "🔥 Heatmap & Correlation",
        "📊 City Comparison",
    ]
)

# ---------- TAB 1: Temperature Trends ----------
with tab1:
    st.subheader("Average Temperature Trends")
    fig = px.line(
        df,
        x="date",
        y="temp_avg",
        color="city",
        color_discrete_map=COLORS,
        labels={"temp_avg": "Temperature (°C)", "date": "Date"},
        template="plotly_white",
    )
    fig.update_layout(height=500, hovermode="x unified", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        "**Insight:** Seasonal patterns are clearly visible. Mumbai shows the strongest monsoon-related temperature swings."
    )

# ---------- TAB 2: Anomaly Detection ----------
with tab2:
    st.subheader("Temperature Anomalies (Isolation Forest)")
    fig2 = go.Figure()
    for city in df["city"].unique():
        city_df = df[df["city"] == city]
        fig2.add_trace(
            go.Scatter(
                x=city_df["date"],
                y=city_df["temp_avg"],
                mode="lines",
                name=city,
                line=dict(color=COLORS.get(city, "#64748b"), width=1.5),
                opacity=0.8,
            )
        )
        anom = city_df[city_df["is_anomaly"]]
        if not anom.empty:
            fig2.add_trace(
                go.Scatter(
                    x=anom["date"],
                    y=anom["temp_avg"],
                    mode="markers",
                    name=f"{city} Anomaly",
                    marker=dict(color="red", size=9, symbol="x"),
                    showlegend=False,
                )
            )
    fig2.update_layout(
        height=500,
        template="plotly_white",
        hovermode="x unified",
        yaxis_title="Temperature (°C)",
    )
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown(
        f"**{int(df['is_anomaly'].sum())} anomalies** detected across all cities (shown as red × markers)."
    )

# ---------- TAB 3: Precipitation ----------
with tab3:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Precipitation Distribution")
        fig3 = px.box(
            df,
            x="city",
            y="precipitation",
            color="city",
            color_discrete_map=COLORS,
            template="plotly_white",
        )
        fig3.update_layout(showlegend=False, height=450)
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.subheader("Total Precipitation by City")
        rain_sum = df.groupby("city", as_index=False)["precipitation"].sum()
        fig4 = px.bar(
            rain_sum,
            x="city",
            y="precipitation",
            color="city",
            color_discrete_map=COLORS,
            template="plotly_white",
            labels={"precipitation": "Total Precipitation (mm)"},
        )
        fig4.update_layout(showlegend=False, height=450)
        st.plotly_chart(fig4, use_container_width=True)

# ---------- TAB 4: Heatmap & Correlation ----------
with tab4:
    st.subheader("Monthly Average Temperature Heatmap")
    monthly = df.groupby(["city", "month"], as_index=False)["temp_avg"].mean()
    pivot = monthly.pivot(index="city", columns="month", values="temp_avg")
    month_labels = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    pivot = pivot.rename(columns=month_labels)

    fig5 = px.imshow(
        pivot,
        labels=dict(x="Month", y="City", color="Avg Temp (°C)"),
        color_continuous_scale="RdYlBu_r",
        aspect="auto",
    )
    fig5.update_layout(height=400)
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Feature Correlation (Selected City)")
    available_cities = sorted(df["city"].unique().tolist())
    city_corr = st.selectbox("Choose city for correlation", available_cities)

    corr_cols = [
        c
        for c in ("temp_avg", "temp_min", "temp_max", "precipitation", "wind_speed", "pressure")
        if c in df.columns
    ]
    corr = df[df["city"] == city_corr][corr_cols].corr()
    fig6 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto")
    fig6.update_layout(height=450)
    st.plotly_chart(fig6, use_container_width=True)

# ---------- TAB 5: City Comparison ----------
with tab5:
    st.subheader("City Comparison – Key Metrics")
    summary = (
        df.groupby("city", as_index=False)
        .agg(
            temp_avg=("temp_avg", "mean"),
            precipitation=("precipitation", "sum"),
            wind_speed=("wind_speed", "mean"),
            temp_range=("temp_range", "mean"),
            is_anomaly=("is_anomaly", "sum"),
        )
        .round(2)
    )
    summary.columns = [
        "City",
        "Avg Temp (°C)",
        "Total Rain (mm)",
        "Avg Wind (km/h)",
        "Avg Daily Range (°C)",
        "Anomalies",
    ]

    try:
        styled = summary.style.background_gradient(
            cmap="Blues", subset=["Avg Temp (°C)"]
        ).background_gradient(cmap="Greens", subset=["Total Rain (mm)"])
        st.dataframe(styled, use_container_width=True)
    except Exception:
        st.dataframe(summary, use_container_width=True)

    st.markdown("### Insights")
    st.markdown(
        """
- **Mumbai** typically shows the highest total precipitation due to the monsoon.
- **Tokyo** and **New York** often have similar average temperatures but different variability.
- Coastal cities (Sydney, Tokyo) usually have smaller daily temperature ranges.
- Anomalies help identify extreme weather events worth investigating further.
"""
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption("Built with Streamlit + Meteostat + Plotly | Data Science Portfolio Project")
