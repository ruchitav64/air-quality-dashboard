
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import zipfile
from io import BytesIO

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Spatio-Temporal Air Quality Analysis",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
}

[data-testid="stMetric"] {
    background-color: #17243A;
    border: 1px solid #293B56;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

h1, h2, h3 {
    color: #F8FAFC;
}

.stTabs [data-baseweb="tab"] {
    color: #CBD5E1;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #293B56;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. TITLE
# --------------------------------------------------

st.markdown("""
# 🌫️ Spatio-Temporal Air Quality Analysis

### Beijing Air Quality Intelligence Platform

**Spatio-Temporal Analysis | Missing Data Research |
Next-Hour PM2.5 Forecasting**

---
""")


# --------------------------------------------------
# 4. FILE UPLOAD
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def load_results(zip_bytes):

    data = {}

    with zipfile.ZipFile(BytesIO(zip_bytes)) as archive:

        for filename in archive.namelist():

            if filename.endswith(".csv"):

                data[filename] = pd.read_csv(
                    archive.open(filename)
                )

            elif filename.endswith(".json"):

                import json

                data[filename] = json.load(
                    archive.open(filename)
                )

    return data


@st.cache_data(show_spinner=False)
def load_clean_data(file_bytes):

    df = pd.read_csv(BytesIO(file_bytes))

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

    if "target_timestamp" in df.columns:
        df["target_timestamp"] = pd.to_datetime(
            df["target_timestamp"],
            errors="coerce"
        )

    return df


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

st.sidebar.title("🌫️ AIRVISION")

st.sidebar.caption(
    "Data Visualization & Analytics Project"
)

st.sidebar.markdown("---")

st.sidebar.subheader("Upload Project Data")

zip_file = st.sidebar.file_uploader(
    "Upload DVA_Project_Results.zip",
    type=["zip"]
)

clean_file = st.sidebar.file_uploader(
    "Upload Cleaned Air Quality CSV",
    type=["csv"]
)

results = {}
df = pd.DataFrame()

if zip_file:

    results = load_results(zip_file.getvalue())

    st.sidebar.success("Results loaded!")

if clean_file:

    df = load_clean_data(
        clean_file.getvalue()
    )

    st.sidebar.success("Dataset loaded!")

# --------------------------------------------------
# 6. LOAD RESULTS HELPER
# --------------------------------------------------

def get_result(filename):

    return results.get(
        filename,
        pd.DataFrame()
    )


# --------------------------------------------------
# 7. NAVIGATION
# --------------------------------------------------

pages = [
    "🏠 Overview",
    "📊 Exploratory Analysis",
    "🧹 Data Quality",
    "🧪 Imputation Lab",
    "🤖 Model Comparison",
    "📍 Station Intelligence",
    "🎯 Prediction Insights",
    "💡 Key Findings"
]

page = st.sidebar.radio(
    "NAVIGATION",
    pages
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "M.Tech | Data Visualization and Analytics"
)


# --------------------------------------------------
# 8. OVERVIEW PAGE
# --------------------------------------------------

if page == "🏠 Overview":

    st.title("Project Overview")

    st.write(
        "An interactive investigation of air quality "
        "patterns, missing-value reconstruction and "
        "next-hour PM2.5 forecasting across Beijing."
    )

    if df.empty:

        st.warning(
            "Upload the cleaned dataset to activate "
            "the interactive overview."
        )

    else:

        total_records = len(df)

        total_stations = (
            df["station"].nunique()
            if "station" in df else 0
        )

        missing_pm25 = (
            df["PM2.5"].isna().sum()
            if "PM2.5" in df else 0
        )

        missing_pct = (
            missing_pm25 / total_records * 100
            if total_records else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Records",
            f"{total_records:,}"
        )

        c2.metric(
            "Monitoring Stations",
            total_stations
        )

        c3.metric(
            "Missing PM2.5",
            f"{missing_pm25:,}"
        )

        c4.metric(
            "PM2.5 Missing %",
            f"{missing_pct:.2f}%"
        )

        st.markdown("### Dataset Preview")

        st.dataframe(
            df.head(15),
            use_container_width=True
        )

        st.markdown("### PM2.5 Distribution")

        if "PM2.5" in df.columns:

            fig = px.histogram(
                df,
                x="PM2.5",
                nbins=70,
                marginal="box",
                title="Distribution of PM2.5",
                color_discrete_sequence=["#38BDF8"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    test = get_result(
        "forecast_test_results.csv"
    )

    if not test.empty:

        best = test.sort_values(
            "RMSE"
        ).iloc[0]

        st.markdown("### Best Test Configuration")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Best Model",
            best["Model"]
        )

        c2.metric(
            "Test RMSE",
            f'{best["RMSE"]:.4f}'
        )

        c3.metric(
            "Test R²",
            f'{best["R2"]:.4f}'
        )


# --------------------------------------------------
# 9. DATA AVAILABILITY CHECK
# --------------------------------------------------

if page != "🏠 Overview":

    st.markdown("---")

    st.caption(
        "Select a page using the navigation sidebar."
    )



# ==================================================
# PAGE 2: EXPLORATORY DATA ANALYSIS
# ==================================================

if page == "📊 Exploratory Analysis":

    st.title("📊 Exploratory Data Analysis")

    if df.empty:
        st.warning("Upload the cleaned dataset first.")

    else:

        required = ["station", "timestamp"]

        if not all(c in df.columns for c in required):
            st.error("Dataset is missing station or timestamp.")
            st.stop()

        eda = df.copy()

        eda["timestamp"] = pd.to_datetime(
            eda["timestamp"],
            errors="coerce"
        )

        eda = eda.dropna(subset=["timestamp"])

        stations = sorted(
            eda["station"].dropna().unique()
        )

        pollutants = [
            c for c in [
                "PM2.5", "PM10", "SO2",
                "NO2", "CO", "O3"
            ]
            if c in eda.columns
        ]

        c1, c2 = st.columns(2)

        with c1:
            station = st.selectbox(
                "Select Monitoring Station",
                ["All Stations"] + stations
            )

        with c2:
            pollutant = st.selectbox(
                "Select Pollutant",
                pollutants
            )

        if station != "All Stations":
            eda = eda[eda["station"] == station]

        eda["hour"] = eda["timestamp"].dt.hour
        eda["month"] = eda["timestamp"].dt.month

        eda["season"] = eda["month"].map({
            12: "Winter", 1: "Winter", 2: "Winter",
            3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer",
            9: "Autumn", 10: "Autumn", 11: "Autumn"
        })

        # TIME SERIES

        st.subheader("Pollution Over Time")

        daily = (
            eda.set_index("timestamp")[pollutant]
            .resample("D")
            .mean()
            .reset_index()
        )

        fig = px.line(
            daily,
            x="timestamp",
            y=pollutant,
            title=f"Daily Average {pollutant}",
            template="plotly_dark"
        )

        fig.update_traces(
            line=dict(color="#38BDF8", width=2)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # HOURLY ANALYSIS

        st.subheader("Diurnal Pollution Pattern")

        hourly = (
            eda.groupby("hour")[pollutant]
            .mean()
            .reset_index()
        )

        fig = px.line(
            hourly,
            x="hour",
            y=pollutant,
            markers=True,
            title="Average Pollution by Hour",
            template="plotly_dark"
        )

        fig.update_layout(
            xaxis_title="Hour of Day",
            yaxis_title="Concentration (µg/m³)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # MONTHLY ANALYSIS

        st.subheader("Monthly Pollution Patterns")

        monthly = (
            eda.groupby("month")[pollutant]
            .mean()
            .reset_index()
        )

        fig = px.bar(
            monthly,
            x="month",
            y=pollutant,
            color=pollutant,
            color_continuous_scale="Turbo",
            title="Monthly Average Pollution",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # SEASONAL ANALYSIS

        st.subheader("Seasonal Comparison")

        seasonal = (
            eda.groupby("season", observed=False)[pollutant]
            .agg(["mean", "median", "std"])
            .reset_index()
        )

        fig = px.bar(
            seasonal,
            x="season",
            y="mean",
            error_y="std",
            title="Seasonal Average Pollution",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # STATION COMPARISON

        if station == "All Stations":

            st.subheader("Station-wise Pollution Comparison")

            station_avg = (
                df.groupby("station")[pollutant]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
            )

            fig = px.bar(
                station_avg,
                x=pollutant,
                y="station",
                orientation="h",
                color=pollutant,
                title="Average Pollution Across Stations",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # CORRELATION

        st.subheader("Pollutant Correlation Matrix")

        corr_cols = [
            c for c in [
                "PM2.5", "PM10", "SO2",
                "NO2", "CO", "O3",
                "TEMP", "PRES", "DEWP",
                "RAIN", "WSPM"
            ]
            if c in df.columns
        ]

        if len(corr_cols) >= 2:

            corr = df[corr_cols].corr()

            fig = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Pollutant and Meteorological Correlations",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ==================================================
# PAGE 3: DATA QUALITY
# ==================================================

if page == "🧹 Data Quality":

    st.title("🧹 Data Quality Assessment")

    if df.empty:
        st.warning("Upload the cleaned dataset first.")

    else:

        st.subheader("Missing Value Analysis")

        missing = (
            df.isna()
            .sum()
            .reset_index()
        )

        missing.columns = [
            "Variable", "Missing_Count"
        ]

        missing["Missing_Percentage"] = (
            missing["Missing_Count"] /
            len(df) * 100
        )

        missing = missing.sort_values(
            "Missing_Percentage",
            ascending=False
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Missing Cells",
            f'{missing["Missing_Count"].sum():,}'
        )

        c2.metric(
            "Variables",
            len(df.columns)
        )

        fig = px.bar(
            missing,
            x="Variable",
            y="Missing_Percentage",
            color="Missing_Percentage",
            color_continuous_scale="Reds",
            title="Missingness by Variable",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            missing,
            use_container_width=True
        )

        # STATION MISSINGNESS

        if "station" in df.columns:

            st.subheader("Station-wise Missingness")

            station_missing = (
                df.groupby("station")
                .apply(
                    lambda x: x.isna().mean() * 100,
                    include_groups=False
                )
            )

            fig = px.imshow(
                station_missing,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale="Reds",
                title="Missingness Heatmap by Station",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # DUPLICATE ANALYSIS

        st.subheader("Duplicate Record Analysis")

        if {"station", "timestamp"}.issubset(df.columns):

            duplicates = df.duplicated(
                ["station", "timestamp"]
            ).sum()

            c1, c2 = st.columns(2)

            c1.metric(
                "Duplicate Station-Hour Records",
                f"{duplicates:,}"
            )

            c2.metric(
                "Unique Station-Hour Records",
                f"{df.drop_duplicates(['station', 'timestamp']).shape[0]:,}"
            )

        # NEGATIVE VALUES

        st.subheader("Invalid Measurement Investigation")

        nonnegative = [
            "PM2.5", "PM10", "SO2",
            "NO2", "CO", "O3",
            "RAIN", "WSPM"
        ]

        invalid = {}

        for col in nonnegative:

            if col in df.columns:

                invalid[col] = int(
                    (df[col] < 0).sum()
                )

        if "PRES" in df.columns:

            invalid["PRES"] = int(
                (df["PRES"] <= 0).sum()
            )

        invalid_df = pd.DataFrame(
            list(invalid.items()),
            columns=["Variable", "Invalid_Count"]
        )

        st.dataframe(
            invalid_df,
            use_container_width=True
        )

        st.info(
            "Negative temperature and dew point values "
            "are not automatically considered invalid. "
            "Extreme but plausible PM2.5 observations "
            "should be investigated rather than deleted."
        )

        # EXPORT

        st.subheader("Download Quality Report")

        st.download_button(
            "Download Missingness Report",
            missing.to_csv(index=False),
            file_name="missingness_report.csv",
            mime="text/csv"
        )



# ==================================================
# PAGE 4: IMPUTATION LAB
# ==================================================

if page == "🧪 Imputation Lab":

    st.title("🧪 Comparative Imputation Laboratory")

    random_df = get_result(
        "random_imputation_summary.csv"
    )

    block_df = get_result(
        "block_imputation_summary.csv"
    )

    combined_df = get_result(
        "combined_imputation_summary.csv"
    )

    distribution_df = get_result(
        "distribution_summary.csv"
    )

    methods = ["mean", "median", "forward_fill"]

    labels = {
        "mean": "Mean",
        "median": "Median",
        "forward_fill": "Forward-fill"
    }

    tab1, tab2, tab3, tab4 = st.tabs([
        "Random Missingness",
        "Block Missingness",
        "Method Comparison",
        "Distribution Preservation"
    ])

    # RANDOM MISSINGNESS

    with tab1:

        st.subheader("Artificial Random Missingness")

        if random_df.empty:

            st.warning("Random imputation results unavailable.")

        else:

            rate = st.select_slider(
                "Select Missingness Rate",
                options=sorted(
                    random_df["Missingness_Rate"].unique()
                ),
                value=5.0
            )

            filtered = random_df[
                random_df["Missingness_Rate"] == rate
            ].copy()

            filtered["Method"] = (
                filtered["Method"].map(labels)
            )

            fig = px.bar(
                filtered,
                x="Method",
                y="MAE_Mean",
                error_y="MAE_SD",
                color="Method",
                title=f"MAE at {rate}% Random Missingness",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            fig = px.bar(
                filtered,
                x="Method",
                y="RMSE_Mean",
                error_y="RMSE_SD",
                color="Method",
                title="RMSE Comparison",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                filtered,
                use_container_width=True
            )

            st.caption(
                "Results are averages across five random seeds."
            )

    # BLOCK MISSINGNESS

    with tab2:

        st.subheader("Consecutive Missing-Block Experiment")

        if block_df.empty:

            st.warning("Block experiment results unavailable.")

        else:

            duration = st.select_slider(
                "Missing Gap Duration (Hours)",
                options=sorted(
                    block_df["Block_Hours"].unique()
                ),
                value=24
            )

            filtered = block_df[
                block_df["Block_Hours"] == duration
            ].copy()

            filtered["Method"] = (
                filtered["Method"].map(labels)
            )

            fig = px.bar(
                filtered,
                x="Method",
                y="RMSE_Mean",
                error_y="RMSE_SD",
                color="Method",
                title=f"Reconstruction RMSE: {duration}-Hour Gaps",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                filtered,
                use_container_width=True
            )

            st.info(
                "Forward-fill performance deteriorates as "
                "consecutive missing gaps become longer. "
                "This illustrates the importance of gap duration."
            )

    # COMBINED COMPARISON

    with tab3:

        st.subheader("Random vs Consecutive Missingness")

        if combined_df.empty:

            st.warning("Combined results unavailable.")

        else:

            metric = st.radio(
                "Choose Evaluation Metric",
                ["MAE_Mean", "RMSE_Mean"],
                horizontal=True
            )

            pivot = combined_df.pivot(
                index="Scenario",
                columns="Method",
                values=metric
            )

            fig = px.imshow(
                pivot,
                text_auto=".2f",
                color_continuous_scale="RdYlGn_r",
                aspect="auto",
                title=f"Imputation Performance: {metric}",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # DISTRIBUTION PRESERVATION

    with tab4:

        st.subheader("Statistical Distribution Preservation")

        if distribution_df.empty:

            st.warning("Distribution summary unavailable.")

        else:

            scenario = st.selectbox(
                "Select Scenario",
                sorted(
                    distribution_df["Scenario"].unique()
                )
            )

            subset = distribution_df[
                distribution_df["Scenario"] == scenario
            ].copy()

            metric = st.selectbox(
                "Distribution Metric",
                [
                    "Wasserstein_Mean",
                    "KS_Mean",
                    "SD_Ratio_Mean"
                ]
            )

            fig = px.bar(
                subset,
                x="Method",
                y=metric,
                color="Method",
                title=f"{metric}: {scenario}",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Lower Wasserstein distance and KS statistic "
                "indicate greater similarity to the original "
                "distribution. SD ratio closer to 1 indicates "
                "better standard-deviation preservation."
            )

            st.dataframe(
                subset,
                use_container_width=True
            )



# ==================================================
# PAGE 5: MODEL COMPARISON
# ==================================================

if page == "🤖 Model Comparison":

    st.title("🤖 Forecasting Model Evaluation")

    validation = get_result(
        "forecast_validation_results.csv"
    )

    test = get_result(
        "forecast_test_results.csv"
    )

    generalization = get_result(
        "forecast_generalization_results.csv"
    )

    if validation.empty or test.empty:

        st.warning(
            "Upload validation and test result CSVs."
        )

    else:

        st.subheader("Final Test Performance")

        best = test.sort_values(
            ["RMSE", "MAE"]
        ).iloc[0]

        baseline = test[
            test["Model"] == "Persistence"
        ].iloc[0]

        improvement = (
            1 - best["RMSE"] / baseline["RMSE"]
        ) * 100

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Best Model",
            best["Model"]
        )

        c2.metric(
            "Best RMSE",
            f'{best["RMSE"]:.4f}'
        )

        c3.metric(
            "Best R²",
            f'{best["R2"]:.4f}'
        )

        c4.metric(
            "RMSE Improvement",
            f"{improvement:.2f}%"
        )

        # MODEL FILTERS

        st.markdown("### Interactive Model Comparison")

        metric = st.selectbox(
            "Select Evaluation Metric",
            ["MAE", "RMSE", "R2"]
        )

        stage = st.radio(
            "Evaluation Dataset",
            ["Validation", "Test"],
            horizontal=True
        )

        source = (
            validation if stage == "Validation"
            else test
        )

        fig = px.bar(
            source,
            x="Configuration" if "Configuration" in source.columns else "Model",
            y=metric,
            color="Imputation",
            barmode="group",
            title=f"{stage} {metric} Comparison",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # VALIDATION VS TEST

        st.subheader("Generalization Analysis")

        if not generalization.empty:

            model_choice = st.selectbox(
                "Select Model",
                generalization["Model"].unique()
            )

            selected = generalization[
                generalization["Model"] == model_choice
            ]

            fig = go.Figure()

            for method in selected["Imputation"].unique():

                row = selected[
                    selected["Imputation"] == method
                ].iloc[0]

                fig.add_trace(
                    go.Bar(
                        name=method,
                        x=["Validation", "Test"],
                        y=[
                            row["RMSE_Validation"],
                            row["RMSE_Test"]
                        ]
                    )
                )

            fig.update_layout(
                title=f"{model_choice}: Validation vs Test RMSE",
                barmode="group",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # TRAINING TIME

        st.subheader("Model Training Time")

        if "Training_Time_s" in validation.columns:

            fig = px.bar(
                validation,
                x="Configuration" if "Configuration" in validation.columns else "Model",
                y="Training_Time_s",
                color="Model",
                title="Training Time Comparison",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Complete Validation Results")

        st.dataframe(
            validation,
            use_container_width=True
        )

        st.subheader("Complete Test Results")

        st.dataframe(
            test,
            use_container_width=True
        )


# ==================================================
# PAGE 6: STATION INTELLIGENCE
# ==================================================

if page == "📍 Station Intelligence":

    st.title("📍 Station-wise Forecasting Intelligence")

    station_df = get_result(
        "station_forecast_results.csv"
    )

    if station_df.empty:

        st.warning("Station results unavailable.")

    else:

        stations = sorted(
            station_df["Station"].unique()
        )

        selected_station = st.selectbox(
            "Choose Monitoring Station",
            stations
        )

        filtered = station_df[
            station_df["Station"] == selected_station
        ].copy()

        st.subheader(
            f"Forecasting Results: {selected_station}"
        )

        fig = px.bar(
            filtered,
            x="Configuration",
            y="RMSE",
            color="Model",
            title="RMSE by Forecasting Configuration",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig = px.bar(
            filtered,
            x="Configuration",
            y="MAE",
            color="Imputation",
            title="MAE by Configuration",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            filtered,
            use_container_width=True
        )

        # STATION-WISE SELECTED CONFIGURATION

        st.subheader("Selected Model: Station-wise Improvement")

        selected_model = st.selectbox(
            "Model",
            sorted(station_df["Model"].unique()),
            index=1 if len(station_df["Model"].unique()) > 1 else 0
        )

        selected_method = st.selectbox(
            "Imputation",
            ["forward_fill", "mean", "median"]
        )

        baseline = station_df[
            station_df["Model"] == "Persistence"
        ][["Station", "RMSE"]].rename(
            columns={"RMSE": "Baseline_RMSE"}
        )

        selected = station_df[
            (station_df["Model"] == selected_model) &
            (station_df["Imputation"] == selected_method)
        ].merge(
            baseline,
            on="Station"
        )

        if not selected.empty:

            selected["Improvement_pct"] = (
                1 - selected["RMSE"] /
                selected["Baseline_RMSE"]
            ) * 100

            fig = px.bar(
                selected.sort_values("Improvement_pct"),
                x="Improvement_pct",
                y="Station",
                orientation="h",
                color="Improvement_pct",
                color_continuous_scale="RdYlGn",
                title="RMSE Improvement Over Persistence",
                template="plotly_dark"
            )

            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.metric(
                "Stations Improving Over Baseline",
                f'{(selected["Improvement_pct"] > 0).sum()} / {len(selected)}'
            )


# ==================================================
# PAGE 7: PREDICTION INSIGHTS
# ==================================================

if page == "🎯 Prediction Insights":

    st.title("🎯 Next-Hour PM2.5 Prediction Insights")

    pred = get_result(
        "test_predictions_and_residuals.csv"
    )

    if pred.empty:

        st.warning("Prediction dataset unavailable.")

    else:

        required = [
            "station",
            "Actual",
            "Selected_Prediction"
        ]

        if not all(c in pred.columns for c in required):

            st.error(
                "Prediction CSV is missing required columns."
            )
            st.stop()

        pred = pred.copy()

        if "target_timestamp" in pred.columns:

            pred["target_timestamp"] = pd.to_datetime(
                pred["target_timestamp"],
                errors="coerce"
            )

        stations = sorted(
            pred["station"].dropna().unique()
        )

        station = st.selectbox(
            "Select Station",
            stations
        )

        filtered = pred[
            pred["station"] == station
        ].copy()

        # DATE FILTER

        if "target_timestamp" in filtered.columns:

            min_date = filtered[
                "target_timestamp"
            ].min().date()

            max_date = filtered[
                "target_timestamp"
            ].max().date()

            date_range = st.date_input(
                "Select Prediction Period",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )

            if isinstance(date_range, tuple) and len(date_range) == 2:

                filtered = filtered[
                    filtered["target_timestamp"].dt.date.between(
                        date_range[0],
                        date_range[1]
                    )
                ]

        if filtered.empty:

            st.warning("No observations in this date range.")

        else:

            # CALCULATE RESIDUALS

            filtered["Residual"] = (
                filtered["Selected_Prediction"] -
                filtered["Actual"]
            )

            filtered["Absolute_Error"] = (
                filtered["Residual"].abs()
            )

            mae = filtered["Absolute_Error"].mean()

            rmse = np.sqrt(
                (filtered["Residual"] ** 2).mean()
            )

            bias = filtered["Residual"].mean()

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "MAE",
                f"{mae:.3f}"
            )

            c2.metric(
                "RMSE",
                f"{rmse:.3f}"
            )

            c3.metric(
                "Mean Bias",
                f"{bias:.3f}"
            )

            # ACTUAL VS PREDICTED

            st.subheader("Actual vs Predicted")

            if "target_timestamp" in filtered.columns:

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=filtered["target_timestamp"],
                        y=filtered["Actual"],
                        name="Actual",
                        mode="lines"
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=filtered["target_timestamp"],
                        y=filtered["Selected_Prediction"],
                        name="Predicted",
                        mode="lines"
                    )
                )

                fig.update_layout(
                    title="Next-Hour PM2.5 Forecast",
                    xaxis_title="Target Timestamp",
                    yaxis_title="PM2.5 (µg/m³)",
                    template="plotly_dark"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # SCATTER

            st.subheader("Prediction Accuracy")

            fig = px.scatter(
                filtered,
                x="Actual",
                y="Selected_Prediction",
                opacity=0.4,
                trendline="ols",
                title="Actual vs Predicted Scatter",
                template="plotly_dark"
            )

            lower = min(
                filtered["Actual"].min(),
                filtered["Selected_Prediction"].min()
            )

            upper = max(
                filtered["Actual"].max(),
                filtered["Selected_Prediction"].max()
            )

            fig.add_trace(
                go.Scatter(
                    x=[lower, upper],
                    y=[lower, upper],
                    mode="lines",
                    name="Perfect Prediction",
                    line=dict(dash="dash")
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # RESIDUAL DISTRIBUTION

            st.subheader("Residual Analysis")

            fig = px.histogram(
                filtered,
                x="Residual",
                nbins=70,
                marginal="box",
                title="Prediction Error Distribution",
                template="plotly_dark"
            )

            fig.add_vline(
                x=0,
                line_dash="dash"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # RESIDUAL VS ACTUAL

            fig = px.scatter(
                filtered,
                x="Actual",
                y="Residual",
                opacity=0.4,
                title="Residuals vs Actual PM2.5",
                template="plotly_dark"
            )

            fig.add_hline(
                y=0,
                line_dash="dash"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.download_button(
                "Download Filtered Predictions",
                filtered.to_csv(index=False),
                file_name="filtered_predictions.csv",
                mime="text/csv"
            )


# ==================================================
# PAGE 8: KEY FINDINGS
# ==================================================

if page == "💡 Key Findings":

    st.title("💡 Research Findings & Conclusions")

    st.markdown("""
    ### 1. Missing Data Reconstruction

    The comparative experiments demonstrate that
    the choice of imputation method matters.

    Forward-fill performed strongly under random
    missingness and shorter consecutive gaps.

    Its reconstruction error increased as the
    missing-gap duration increased.

    ### 2. Forecasting Performance

    The final test results show that Random Forest
    with forward-fill achieved the lowest RMSE among
    the seven evaluated configurations.

    ### 3. Validation-Based Model Selection

    The validation procedure selected Linear
    Regression with forward-fill.

    This selection was frozen before final test
    evaluation, preserving the chronological
    evaluation protocol.

    ### 4. Spatial Performance

    The selected Linear Regression configuration
    improved upon persistence across all 12 stations.

    ### 5. Feature Importance

    Historical PM2.5 measurements were among the
    strongest predictors of next-hour concentration.
    """)

    # FEATURE IMPORTANCE

    lr = get_result(
        "linear_regression_coefficients.csv"
    )

    rf = get_result(
        "random_forest_feature_importance.csv"
    )

    tab1, tab2 = st.tabs([
        "Linear Regression",
        "Random Forest"
    ])

    with tab1:

        if not lr.empty:

            lr = lr.sort_values(
                "Absolute_Coefficient",
                ascending=False
            ).head(15)

            fig = px.bar(
                lr,
                x="Coefficient",
                y="Feature",
                orientation="h",
                color="Coefficient",
                color_continuous_scale="RdBu",
                title="Top Linear Regression Coefficients",
                template="plotly_dark"
            )

            fig.update_layout(
                yaxis=dict(autorange="reversed")
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with tab2:

        if not rf.empty:

            rf = rf.sort_values(
                "Importance",
                ascending=False
            ).head(15)

            fig = px.bar(
                rf,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Viridis",
                title="Random Forest Feature Importance",
                template="plotly_dark"
            )

            fig.update_layout(
                yaxis=dict(autorange="reversed")
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("---")

    st.success(
        "Research completed: Data profiling, exploratory "
        "analysis, comparative imputation, leakage-aware "
        "feature engineering and chronological forecasting "
        "evaluation."
    )

    st.markdown("""
    **Project:** Spatio-Temporal Air Quality Analysis

    **Dataset:** UCI Beijing Multi-Site Air Quality

    **Course:** Data Visualization and Analytics
    """)


