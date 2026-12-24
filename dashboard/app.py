
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.predict import run_prediction


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# Custom Styling
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0b1120;
    color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Headings */
h1, h2, h3, h4, p, label {
    color: #f8fafc;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
}

/* Buttons */
.stButton > button {
    background-color: #1e293b;
    color: #ffffff;
    border: 1px solid #475569;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #2563eb;
    color: white;
    border-color: #2563eb;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #172033;
    border: 1px dashed #475569;
    border-radius: 14px;
    padding: 18px;
}

/* Dataframe container */
[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #334155;
}

/* Input labels and general text */
.stMarkdown, .stCaption {
    color: #cbd5e1;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)




# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown("""
<div style="
    background: linear-gradient(120deg, #0f172a, #1e40af);
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 25px;
">
    <h1 style="color: white; margin: 0;">
        ⚙️ Predictive Maintenance
    </h1>
    <p style="
        color: #cbd5e1;
        margin-top: 10px;
        margin-bottom: 0;
        font-size: 16px;
    ">
        AI-powered engine health monitoring and
        Remaining Useful Life prediction.
    </p>
</div>
""", unsafe_allow_html=True)



# --------------------------------------------------
# File Upload
# --------------------------------------------------

st.subheader("Upload Engine Dataset")

uploaded_file = st.file_uploader(
    "Upload your NASA FD001 dataset",
    type=["csv", "txt"]
)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if uploaded_file is not None:

    try:
        with st.spinner("Validating dataset and predicting RUL..."):
            results = run_prediction(uploaded_file)

        if results.empty:
            st.warning("No engine predictions were generated.")

        else:

            st.success(
                f"Prediction completed successfully for "
                f"{len(results)} engines!"
            )

            # --------------------------------------------------
            # Engine Classification
            # --------------------------------------------------

            # Thresholds are configurable project assumptions.
            critical_threshold = 30
            warning_threshold = 80

            results["engine_status"] = results["predicted_RUL"].apply(
                lambda rul:
                    "Critical" if rul <= critical_threshold
                    else "Warning" if rul <= warning_threshold
                    else "Healthy"
            )

            # --------------------------------------------------
            # KPI Metrics
            # --------------------------------------------------

            st.markdown("## 📊 RUL Overview")

            total_engines = len(results)
            average_rul = results["predicted_RUL"].mean()
            lowest_rul = results["predicted_RUL"].min()
            highest_rul = results["predicted_RUL"].max()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Engines", total_engines)

            col2.metric(
                "Average RUL",
                f"{average_rul:.2f} cycles"
            )

            col3.metric(
                "Lowest RUL",
                f"{lowest_rul:.2f} cycles"
            )

            col4.metric(
                "Highest RUL",
                f"{highest_rul:.2f} cycles"
            )

            st.divider()

            # --------------------------------------------------
            # Engine Health Overview
            # --------------------------------------------------

            st.subheader("Engine Health Overview")

            critical_count = (results["engine_status"] == "Critical").sum()
            warning_count = (results["engine_status"] == "Warning").sum()
            healthy_count = (results["engine_status"] == "Healthy").sum()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("🔴 Critical Engines", critical_count)
                critical_clicked = st.button(
                    "View Critical Engines",
                    use_container_width=True
                )

            with col2:
                st.metric("🟠 Warning Engines", warning_count)
                warning_clicked = st.button(
                    "View Warning Engines",
                    use_container_width=True
                )

            with col3:
                st.metric("🟢 Healthy Engines", healthy_count)
                healthy_clicked = st.button(
                    "View Healthy Engines",
                    use_container_width=True
                )

            # Store selected category
            if "selected_status" not in st.session_state:
                st.session_state.selected_status = "All"

            if critical_clicked:
                st.session_state.selected_status = "Critical"

            elif warning_clicked:
                st.session_state.selected_status = "Warning"

            elif healthy_clicked:
                st.session_state.selected_status = "Healthy"

            # Display selected category
            st.divider()

            selected_status = st.session_state.selected_status

            if selected_status == "All":
                filtered_results = results

            else:
                filtered_results = results[
                    results["engine_status"] == selected_status
                ]

            st.subheader(f"{selected_status} Engine Details")

            st.dataframe(
                filtered_results,
                use_container_width=True,
                hide_index=True
            )

            if selected_status != "All":
                if st.button("View All Engines"):
                    st.session_state.selected_status = "All"
                    st.rerun()


            # --------------------------------------------------
            # RUL Distribution
            # --------------------------------------------------

            st.subheader("RUL Distribution")

            fig = px.histogram(
                results,
                x="predicted_RUL",
                nbins=20,
                title="Distribution of Predicted RUL",
                labels={
                    "predicted_RUL": "Predicted RUL (Cycles)",
                    "count": "Number of Engines"
                },
                color_discrete_sequence=["#2563eb"]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#172033",
                plot_bgcolor="#172033",
                font=dict(
                    family="Arial",
                    size=13,
                    color="#f8fafc"
                ),
                title_font_size=20,
                bargap=0.15,
                margin=dict(l=20, r=20, t=60, b=30)
            )

            st.plotly_chart(fig, use_container_width=True)

            st.divider()

            # --------------------------------------------------
            # Engine Status Distribution
            # --------------------------------------------------

            st.subheader("Engine Status Distribution")

            status_counts = (
                results["engine_status"]
                .value_counts()
                .reset_index()
            )

            status_counts.columns = ["Status", "Engines"]

            fig = px.pie(
                status_counts,
                names="Status",
                values="Engines",
                hole=0.5,
                title="Engine Health Categories",
                color="Status",
                color_discrete_map={
                    "Critical": "#ef4444",
                    "Warning": "#f59e0b",
                    "Healthy": "#22c55e"
                }
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#172033",
                plot_bgcolor="#172033",
                font=dict(color="#f8fafc")
            )

            st.plotly_chart(fig, use_container_width=True)

            st.divider()

            # --------------------------------------------------
            # Download Filtered Results
            # --------------------------------------------------

            csv_data = filtered_results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label=f"📥 Download {selected_status} Engine Results",
                data=csv_data,
                file_name=f"{selected_status.lower()}_engine_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )


    except Exception as e:
        st.error(f"Unable to process dataset: {e}")

else:
    st.info(
        "Upload a NASA FD001 CSV or TXT dataset to begin RUL prediction."
    )
