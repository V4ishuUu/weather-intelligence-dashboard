import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import meteostat as ms
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Weather Intelligence Dashboard",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a clean look
st.markdown("""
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
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🌤️ Weather Intelligence")
st.sidebar.markdown("Multi-city weather analysis dashboard")

cities = {
    "New York": ms.Point(40.7128, -74.0060),
    "London": ms.Point(51.5074, -0.1278),
    "Tokyo": ms.Point(35.6762, 139.6503),
    "Mumbai": ms.Point(19.0760, 72.8777),
    "Sydney": ms.Point(-33.8688, 151.2093),
}

selected_cities = st.sidebar.multiselect(
    "Select Cities",
    options=list(cities.keys()),
    default=["New York", "London", "Tokyo", "Mumbai"]
)

years = st.sidebar.slider("Years of data", 1, 5, 3)

st.sidebar.markdown("---")
st.sidebar.info("Data source: Meteostat (public weather data)")

# ============================================================
# DATA LOADING (with caching)
# ============================================================
@st.cache_data(ttl=3600)
def load_data(selected_cities, years):
    end = datetime.now()
    start = end - timedelta(days=years * 365)
    
    all_data = []
    for city_name in selected_cities:
        location = cities[city_name]
        try:
            stations = ms.stations.nearby(location, limit=3)
            target = stations.index[0] if (stations is not None and not stations.empty) else location
            ts = ms.daily(target, start.date(), end.date())
            data = ts.fetch() if ts is not None else None
        except Exception:
            data = None

        if data is None or data.empty:
            continue

        data = data.reset_index()
        # Meteostat v2 uses 'temp' instead of 'tavg' for average temperature
        if "temp" in data.columns and "tavg" not in data.columns:
            data["tavg"] = data["temp"]
        data["city"] = city_name
        all_data.append(data)
        
    if not all_data:
        return pd.DataFrame()
    
    df = pd.concat(all_data, ignore_index=True)
    
    # Cleaning
    df = df.rename(columns={
        "time": "date",
        "tavg": "temp_avg",
        "tmin": "temp_min",
        "tmax": "temp_max",
        "prcp": "precipitation",
        "wspd": "wind_speed",
        "pres": "pressure"
    })
    
    cols = ["date", "city", "temp_avg", "temp_min", "temp_max", 
            "precipitation", "wind_speed", "pressure"]
    df = df[[c for c in cols if c in df.columns]]
    
    df["date"] = pd.to_datetime(df["date"])
    
    # Fill missing values
    for col in ["temp_avg", "temp_min", "temp_max", "wind_speed", "pressure"]:
        if col in df.columns:
            df[col] = df.groupby("city")[col].transform(lambda x: x.fillna(x.median()))
    
    if "precipitation" in df.columns:
        df["precipitation"] = df["precipitation"].fillna(0)
    
    df = df.dropna()
    
    # Feature engineering
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["temp_range"] = df["temp_max"] - df["temp_min"]
    
    # Anomaly detection
    def detect_anomalies(group):
        if len(group) < 30:
            group["is_anomaly"] = False
            return group
        model = IsolationForest(contamination=0.03, random_state=42)
        preds = model.fit_predict(group[["temp_avg"]])
        group["is_anomaly"] = preds == -1
        return group
    
    df = df.groupby("city", group_keys=False).apply(detect_anomalies)
    
    return df

# Load data
with st.spinner("Fetching and cleaning weather data..."):
    df = load_data(selected_cities, years)

if df.empty:
    st.error("No data could be loaded. Please try different cities or check your connection.")
    st.stop()

# ============================================================
# HEADER + KPI CARDS
# ============================================================
st.title("Weather Intelligence Dashboard")
st.markdown(f"**Analyzing {len(selected_cities)} cities • Last {years} years • {len(df):,} daily records**")

# KPI row
col1, col2, col3, col4 = st.columns(4)

avg_temp = df["temp_avg"].mean()
total_rain = df["precipitation"].sum()
anomaly_count = df["is_anomaly"].sum()
avg_wind = df["wind_speed"].mean()

col1.metric("Avg Temperature", f"{avg_temp:.1f} °C")
col2.metric("Total Precipitation", f"{total_rain:,.0f} mm")
col3.metric("Temperature Anomalies", f"{anomaly_count}")
col4.metric("Avg Wind Speed", f"{avg_wind:.1f} km/h")

st.markdown("---")

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Temperature Trends", 
    "🚨 Anomaly Detection", 
    "🌧️ Precipitation", 
    "🔥 Heatmap & Correlation", 
    "📊 City Comparison"
])

colors = {
    "New York": "#3b82f6",
    "London": "#f59e0b",
    "Tokyo": "#10b981",
    "Mumbai": "#ef4444",
    "Sydney": "#8b5cf6"
}

# ---------- TAB 1: Temperature Trends ----------
with tab1:
    st.subheader("Average Temperature Trends")
    
    fig = px.line(
        df, x="date", y="temp_avg", color="city",
        color_discrete_map=colors,
        labels={"temp_avg": "Temperature (°C)", "date": "Date"},
        template="plotly_white"
    )
    fig.update_layout(height=500, hovermode="x unified", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("**Insight:** Seasonal patterns are clearly visible. Mumbai shows the strongest monsoon-related temperature swings.")

# ---------- TAB 2: Anomaly Detection ----------
with tab2:
    st.subheader("Temperature Anomalies (Isolation Forest)")
    
    fig2 = go.Figure()
    for city in selected_cities:
        city_df = df[df["city"] == city]
        fig2.add_trace(go.Scatter(
            x=city_df["date"], y=city_df["temp_avg"],
            mode="lines", name=city,
            line=dict(color=colors.get(city, "#64748b"), width=1.5),
            opacity=0.8
        ))
        
        anom = city_df[city_df["is_anomaly"]]
        fig2.add_trace(go.Scatter(
            x=anom["date"], y=anom["temp_avg"],
            mode="markers", name=f"{city} Anomaly",
            marker=dict(color="red", size=9, symbol="x"),
            showlegend=False
        ))
    
    fig2.update_layout(
        height=500,
        template="plotly_white",
        hovermode="x unified",
        yaxis_title="Temperature (°C)"
    )
    st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown(f"**{anomaly_count} anomalies** detected across all cities (shown as red × markers). These usually correspond to heatwaves or unusual cold spells.")

# ---------- TAB 3: Precipitation ----------
with tab3:
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("Precipitation Distribution")
        fig3 = px.box(
            df, x="city", y="precipitation", color="city",
            color_discrete_map=colors,
            template="plotly_white"
        )
        fig3.update_layout(showlegend=False, height=450)
        st.plotly_chart(fig3, use_container_width=True)
    
    with col_b:
        st.subheader("Total Precipitation by City")
        rain_sum = df.groupby("city")["precipitation"].sum().reset_index()
        fig4 = px.bar(
            rain_sum, x="city", y="precipitation", color="city",
            color_discrete_map=colors,
            template="plotly_white",
            labels={"precipitation": "Total Precipitation (mm)"}
        )
        fig4.update_layout(showlegend=False, height=450)
        st.plotly_chart(fig4, use_container_width=True)

# ---------- TAB 4: Heatmap & Correlation ----------
with tab4:
    st.subheader("Monthly Average Temperature Heatmap")
    
    monthly = df.groupby(["city", "month"])["temp_avg"].mean().reset_index()
    pivot = monthly.pivot(index="city", columns="month", values="temp_avg")
    
    fig5 = px.imshow(
        pivot,
        labels=dict(x="Month", y="City", color="Avg Temp (°C)"),
        x=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
        color_continuous_scale="RdYlBu_r",
        aspect="auto"
    )
    fig5.update_layout(height=400)
    st.plotly_chart(fig5, use_container_width=True)
    
    st.subheader("Feature Correlation (Selected City)")
    city_corr = st.selectbox("Choose city for correlation", selected_cities)
    
    corr_cols = ["temp_avg", "temp_min", "temp_max", "precipitation", "wind_speed", "pressure"]
    corr_cols = [c for c in corr_cols if c in df.columns]
    
    corr = df[df["city"] == city_corr][corr_cols].corr()
    
    fig6 = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto"
    )
    fig6.update_layout(height=450)
    st.plotly_chart(fig6, use_container_width=True)

# ---------- TAB 5: City Comparison ----------
with tab5:
    st.subheader("City Comparison – Key Metrics")
    
    summary = df.groupby("city").agg({
        "temp_avg": "mean",
        "precipitation": "sum",
        "wind_speed": "mean",
        "temp_range": "mean",
        "is_anomaly": "sum"
    }).round(2).reset_index()
    
    summary.columns = [
        "City", "Avg Temp (°C)", "Total Rain (mm)",
        "Avg Wind (km/h)", "Avg Daily Range (°C)", "Anomalies"
    ]
    
    st.dataframe(
        summary.style.background_gradient(cmap="Blues", subset=["Avg Temp (°C)"])
                     .background_gradient(cmap="Greens", subset=["Total Rain (mm)"]),
        use_container_width=True
    )
    
    st.markdown("### Insights")
    st.markdown("""
    - **Mumbai** typically shows the highest total precipitation due to the monsoon.
    - **Tokyo** and **New York** often have similar average temperatures but different variability.
    - Coastal cities (Sydney, Tokyo) usually have smaller daily temperature ranges.
    - Anomalies help identify extreme weather events worth investigating further.
    """)

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption("Built with Streamlit + Meteostat + Plotly | Data Science Portfolio Project")
