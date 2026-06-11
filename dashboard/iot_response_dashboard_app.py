
"""
Streamlit dashboard for thesis project:
Prediction and Anomaly Detection of Response Times in IoT Devices Using Machine Learning.

How to run:
    pip install streamlit pandas plotly scikit-learn
    streamlit run iot_response_dashboard_app.py

Put these CSV files in the same folder:
    - model_ready_rpc_without_telemetry_v2.csv
    - combined_metadata_2025_2026.csv

Optional generated files:
    - dashboard_anomaly_events.csv
    - dashboard_device_risk_summary.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="IoT Response Time & Telemetry Dashboard",
    page_icon="📡",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
RPC_READY_FILE = BASE_DIR / "model_ready_rpc_without_telemetry_v2.csv"
TELEMETRY_FILE = BASE_DIR / "combined_metadata_2025_2026.csv"
ANOMALY_FILE = BASE_DIR / "dashboard_anomaly_events.csv"
RISK_FILE = BASE_DIR / "dashboard_device_risk_summary.csv"


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


@st.cache_data
def prepare_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load precomputed dashboard files, or compute telemetry matching + Isolation Forest."""
    if ANOMALY_FILE.exists() and RISK_FILE.exists():
        events = load_csv(ANOMALY_FILE)
        risk = load_csv(RISK_FILE)
        events["timestamp"] = _to_datetime(events["timestamp"])
        return events, risk

    if not RPC_READY_FILE.exists():
        st.error(f"Missing {RPC_READY_FILE.name}")
        st.stop()

    rpc = load_csv(RPC_READY_FILE)
    rpc["uuid"] = rpc["uuid"].astype(str)
    rpc["timestamp"] = _to_datetime(rpc["timestamp"])

    if TELEMETRY_FILE.exists():
        telemetry = load_csv(TELEMETRY_FILE)
        telemetry["uuid"] = telemetry["uuid"].astype(str)
        telemetry["timestamp"] = _to_datetime(telemetry["timestamp"])

        for col in ["rsrp", "uptime", "reset_reason"]:
            if col in telemetry.columns:
                telemetry[col] = pd.to_numeric(telemetry[col], errors="coerce")

        if "just_booted" in telemetry.columns:
            telemetry["just_booted"] = telemetry["just_booted"].map(
                {"t": 1, "f": 0, True: 1, False: 0}
            ).fillna(pd.to_numeric(telemetry["just_booted"], errors="coerce"))

        telemetry = telemetry.dropna(subset=["uuid", "timestamp"]).sort_values(["uuid", "timestamp"])
        rpc_sorted = rpc.dropna(subset=["uuid", "timestamp"]).sort_values(["uuid", "timestamp"])

        telemetry_cols = [
            col for col in ["uuid", "timestamp", "rsrp", "uptime", "just_booted", "reset_reason"]
            if col in telemetry.columns
        ]

        matched_parts = []
        for uuid, rpc_group in rpc_sorted.groupby("uuid", sort=False):
            tel_group = telemetry.loc[telemetry["uuid"] == uuid, telemetry_cols].sort_values("timestamp")

            if tel_group.empty:
                result = rpc_group.copy()
                result["telemetry_timestamp"] = pd.NaT
                for col in ["rsrp", "uptime", "just_booted", "reset_reason"]:
                    if col not in result.columns:
                        result[col] = np.nan
            else:
                result = pd.merge_asof(
                    rpc_group.sort_values("timestamp"),
                    tel_group.rename(columns={"timestamp": "telemetry_timestamp"}).sort_values("telemetry_timestamp"),
                    left_on="timestamp",
                    right_on="telemetry_timestamp",
                    direction="backward",
                    tolerance=pd.Timedelta(hours=6),
                    suffixes=("", "_telemetry"),
                )
                if "uuid_telemetry" in result.columns:
                    result = result.drop(columns=["uuid_telemetry"])

            matched_parts.append(result)

        events = pd.concat(matched_parts, ignore_index=True)
        events["telemetry_matched"] = events["telemetry_timestamp"].notna().astype(int)
        events["telemetry_age_seconds"] = (
            events["timestamp"] - pd.to_datetime(events["telemetry_timestamp"], errors="coerce")
        ).dt.total_seconds()
    else:
        events = rpc.copy()
        events["telemetry_matched"] = 0
        events["telemetry_age_seconds"] = np.nan

    numeric_cols = [
        "response_time", "response_time_clipped", "log_response_time_clipped",
        "time_since_prev_rpc_seconds", "prev_response_time",
        "rolling_mean_response_time_5", "rolling_mean_response_time_10",
        "rolling_failure_rate_10", "previous_unlock_count", "hour", "weekday",
        "problematic_event", "rsrp", "uptime", "just_booted", "reset_reason",
        "telemetry_matched", "telemetry_age_seconds"
    ]
    for col in numeric_cols:
        if col in events.columns:
            events[col] = pd.to_numeric(events[col], errors="coerce")

    anomaly_features = [
        "response_time_clipped", "log_response_time_clipped", "time_since_prev_rpc_seconds",
        "prev_response_time", "rolling_mean_response_time_5", "rolling_mean_response_time_10",
        "rolling_failure_rate_10", "previous_unlock_count", "hour", "weekday",
        "rsrp", "uptime", "just_booted", "reset_reason", "telemetry_matched",
        "telemetry_age_seconds"
    ]
    anomaly_features = [col for col in anomaly_features if col in events.columns]

    anomaly_events = events.loc[events["response_time"].notna()].copy()
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X = preprocessor.fit_transform(anomaly_events[anomaly_features])

    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    anomaly_events["anomaly_raw_label"] = model.fit_predict(X)
    anomaly_events["is_anomaly"] = (anomaly_events["anomaly_raw_label"] == -1).astype(int)
    anomaly_events["anomaly_score"] = -model.score_samples(X)
    anomaly_events["is_extreme_response_time"] = (anomaly_events["response_time"] > 10).astype(int)

    def assign_risk(row):
        if row["is_extreme_response_time"] == 1:
            return "high"
        if row["is_anomaly"] == 1 and row.get("problematic_event", 0) == 1:
            return "high"
        if row.get("problematic_event", 0) == 1 or row["is_anomaly"] == 1:
            return "medium"
        return "low"

    anomaly_events["combined_risk_level"] = anomaly_events.apply(assign_risk, axis=1)

    risk = (
        anomaly_events.groupby("uuid")
        .agg(
            total_observed_events=("uuid", "size"),
            anomalies=("is_anomaly", "sum"),
            problematic_events=("problematic_event", "sum"),
            extreme_or_late_ack_events=("is_extreme_response_time", "sum"),
            high_risk_events=("combined_risk_level", lambda s: (s == "high").sum()),
            medium_risk_events=("combined_risk_level", lambda s: (s == "medium").sum()),
            mean_response_time=("response_time", "mean"),
            median_response_time=("response_time", "median"),
            max_response_time=("response_time", "max"),
            mean_anomaly_score=("anomaly_score", "mean"),
            mean_rsrp=("rsrp", "mean") if "rsrp" in anomaly_events.columns else ("uuid", "size"),
            telemetry_match_rate=("telemetry_matched", "mean"),
        )
        .reset_index()
    )

    risk["anomaly_rate_percent"] = 100 * risk["anomalies"] / risk["total_observed_events"]
    risk["problematic_rate_percent"] = 100 * risk["problematic_events"] / risk["total_observed_events"]
    risk["high_risk_rate_percent"] = 100 * risk["high_risk_events"] / risk["total_observed_events"]
    risk["telemetry_match_rate_percent"] = 100 * risk["telemetry_match_rate"]

    risk = risk.sort_values(["high_risk_rate_percent", "anomaly_rate_percent"], ascending=False)
    return anomaly_events, risk


st.title("IoT Response Time and Telemetry Dashboard")
st.markdown(
    """
    This dashboard converts the thesis notebook into an operational monitoring view.
    It highlights slow RPC responses, missing/late acknowledgements, device-level risk,
    telemetry coverage, and Isolation Forest anomalies.
    """
)

events, risk = prepare_dashboard_data()

with st.sidebar:
    st.header("Filters")
    all_devices = sorted(events["uuid"].dropna().astype(str).unique())
    selected_devices = st.multiselect("Devices", all_devices, default=all_devices[: min(10, len(all_devices))])
    risk_levels = st.multiselect(
        "Risk level",
        sorted(events["combined_risk_level"].dropna().unique()),
        default=sorted(events["combined_risk_level"].dropna().unique()),
    )
    min_date = events["timestamp"].min()
    max_date = events["timestamp"].max()
    date_range = st.date_input("Date range", value=(min_date.date(), max_date.date()))

filtered = events.copy()
if selected_devices:
    filtered = filtered[filtered["uuid"].astype(str).isin(selected_devices)]
if risk_levels:
    filtered = filtered[filtered["combined_risk_level"].isin(risk_levels)]
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
    filtered = filtered[(filtered["timestamp"] >= start) & (filtered["timestamp"] < end)]

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Events", f"{len(filtered):,}")
kpi2.metric("Devices", filtered["uuid"].nunique())
kpi3.metric("Problematic rate", f"{100 * filtered['problematic_event'].fillna(0).mean():.1f}%")
kpi4.metric("Anomaly rate", f"{100 * filtered['is_anomaly'].mean():.1f}%")
kpi5.metric("Telemetry match", f"{100 * filtered['telemetry_matched'].mean():.1f}%")

tab_overview, tab_devices, tab_telemetry, tab_models, tab_data = st.tabs(
    ["Overview", "Device risk", "Telemetry", "Model results", "Data"]
)

with tab_overview:
    quality_counts = filtered["response_quality_v2"].fillna("unknown").value_counts().reset_index()
    quality_counts.columns = ["response_quality", "events"]
    st.plotly_chart(
        px.bar(quality_counts, x="response_quality", y="events", title="Response quality distribution"),
        use_container_width=True,
    )

    plot_df = filtered.sort_values("timestamp")
    if len(plot_df) > 4000:
        anomaly_part = plot_df[plot_df["is_anomaly"] == 1]
        normal_part = plot_df[plot_df["is_anomaly"] == 0].sample(
            min(3000, (plot_df["is_anomaly"] == 0).sum()), random_state=42
        )
        plot_df = pd.concat([anomaly_part, normal_part]).sort_values("timestamp")

    fig = px.scatter(
        plot_df,
        x="timestamp",
        y="response_time",
        color="combined_risk_level",
        hover_data=["uuid", "response_quality_v2", "is_anomaly", "rsrp", "anomaly_score"],
        title="Response time events by combined risk level",
    )
    fig.update_yaxes(type="log", title="Response time seconds, log scale")
    st.plotly_chart(fig, use_container_width=True)

with tab_devices:
    risk_filtered = risk[risk["uuid"].astype(str).isin(filtered["uuid"].astype(str).unique())]
    st.dataframe(risk_filtered, use_container_width=True)

    top_risk = risk_filtered.head(20)
    st.plotly_chart(
        px.bar(
            top_risk,
            x="uuid",
            y=["high_risk_rate_percent", "anomaly_rate_percent", "problematic_rate_percent"],
            barmode="group",
            title="Top devices by risk indicators",
        ),
        use_container_width=True,
    )

with tab_telemetry:
    if "rsrp" in filtered.columns:
        rsrp_df = filtered[filtered["rsrp"].notna()]
        if len(rsrp_df) > 4000:
            rsrp_df = rsrp_df.sample(4000, random_state=42)

        fig = px.scatter(
            rsrp_df,
            x="rsrp",
            y="response_time",
            color="is_anomaly",
            hover_data=["uuid", "timestamp", "response_quality_v2", "combined_risk_level"],
            title="RSRP signal strength vs response time",
        )
        fig.update_yaxes(type="log", title="Response time seconds, log scale")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No RSRP column found.")

    st.markdown(
        """
        Telemetry is matched using the latest known telemetry record before the RPC event.
        This avoids future-data leakage and makes the dashboard closer to a real monitoring scenario.
        """
    )

with tab_models:
    model_comp = pd.DataFrame([
        {"model": "Random Forest RPC-only", "accuracy": 0.953766, "balanced_accuracy": 0.814994, "macro_f1": 0.861763, "precision_problematic": 0.906863, "recall_problematic": 0.637931, "f1_problematic": 0.748988, "roc_auc": 0.918586, "average_precision": 0.764096},
        {"model": "Random Forest RPC + telemetry", "accuracy": 0.925056, "balanced_accuracy": 0.796270, "macro_f1": 0.835876, "precision_problematic": 0.863014, "recall_problematic": 0.610169, "f1_problematic": 0.714894, "roc_auc": 0.915791, "average_precision": 0.773658},
        {"model": "XGBoost RPC-only", "accuracy": 0.939970, "balanced_accuracy": 0.789079, "macro_f1": 0.824649, "precision_problematic": 0.797235, "recall_problematic": 0.596552, "f1_problematic": 0.682446, "roc_auc": 0.936323, "average_precision": 0.767733},
        {"model": "XGBoost RPC + telemetry", "accuracy": 0.910142, "balanced_accuracy": 0.789436, "macro_f1": 0.813008, "precision_problematic": 0.755952, "recall_problematic": 0.615012, "f1_problematic": 0.678238, "roc_auc": 0.911484, "average_precision": 0.763195},
    ])
    st.dataframe(model_comp.sort_values("f1_problematic", ascending=False), use_container_width=True)
    st.plotly_chart(
        px.bar(
            model_comp.sort_values("f1_problematic", ascending=False),
            x="model",
            y=["f1_problematic", "recall_problematic", "macro_f1"],
            barmode="group",
            title="Model comparison",
        ),
        use_container_width=True,
    )

with tab_data:
    st.subheader("Filtered event data")
    st.dataframe(filtered, use_container_width=True)
    st.download_button(
        "Download filtered events as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_iot_events.csv",
        mime="text/csv",
    )
