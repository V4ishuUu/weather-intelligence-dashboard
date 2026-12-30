# Weather Intelligence Dashboard

An end-to-end data science project that collects, cleans, analyzes, and visualizes multi-variable daily weather data across major global cities.

- **Live App:** https://weather-analytics-platform.streamlit.app/
- **Repository:** https://github.com/v4ishuuu/weather-intelligence-dashboard
- **Data Source:** Meteostat (public weather data)

## Dashboard Previews

| Temperature Trends | Anomaly Detection |
| :---: | :---: |
| ![Temperature Trends](preview-1-temperature.jpg) | ![Anomaly Detection](preview-2-anomalies.jpg) |
| **Precipitation** | **Heatmap & Correlation** |
| ![Precipitation](preview-3-precipitation.jpg) | ![Heatmap & Correlation](preview-4-heatman-correlation.jpg) |

### City Comparison
![City Comparison](preview-5-city-comparison.jpg)

## Skills Demonstrated
- Data collection and station-fallback fetching via Meteostat
- Data cleaning, missing-value imputation, and feature engineering (daily temperature range, year/month features)
- Time-series analysis across multiple cities
- Unsupervised anomaly detection (`IsolationForest`)
- Interactive visualizations (Plotly)
- Comparative multi-city reporting

## Dashboard Highlights
- Average temperature trends across 5 cities (New York, London, Tokyo, Mumbai, Sydney) with configurable lookback windows (1–5 years)
- Isolation Forest anomaly detection for extreme temperature events
- Precipitation distribution box plots and total rainfall comparison
- Monthly average temperature heatmap and per-city feature correlation matrix
- Summary metrics comparison table with KPI cards

## Project Structure
- `app.py` — Main Streamlit dashboard application
- `requirements.txt` — Python dependencies for local and cloud runs
- Original Google Colab exploratory notebook (kept in the repository for reference)

## Run Locally
Clone the repository directly from GitHub and run the app:

```bash
git clone [https://github.com/v4ishuuu/weather-intelligence-dashboard.git](https://github.com/v4ishuuu/weather-intelligence-dashboard.git)
cd weather-intelligence-dashboard
pip install -r requirements.txt
streamlit run app.py
