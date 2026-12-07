
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================
# ASTROMIND AI - FINAL DASHBOARD
# ==========================================

st.set_page_config(
    page_title="AstroMind AI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent.parent

DATA_PATH = BASE / "data" / "processed" / "exoplanet_engineered.csv"
MODEL_PATH = BASE / "models" / "astromind_xgboost.joblib"
ENCODER_PATH = BASE / "models" / "label_encoder.joblib"

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background: linear-gradient(135deg,#070B1C,#101632,#17113B);
    color: #F5F7FF;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#10182F,#171334);
    border-right: 1px solid #303C70;
}

.hero {
    background: linear-gradient(110deg,#172957,#31205C);
    border: 1px solid #46518D;
    padding: 45px;
    border-radius: 22px;
    margin-bottom: 30px;
}

.hero h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: 48px;
    color: white;
    letter-spacing: 3px;
}

.hero p {
    color: #B9CCFF;
    font-size: 17px;
}

.section-title {
    font-family: 'Orbitron', sans-serif;
    color: #9DBBFF;
    letter-spacing: 2px;
    font-size: 21px;
    margin-top: 30px;
}

.metric-card {
    background: linear-gradient(145deg,#19264A,#201B46);
    border: 1px solid #394A83;
    padding: 22px;
    border-radius: 17px;
    min-height: 125px;
}

.metric-label {
    color: #A8B9E8;
    font-size: 12px;
    letter-spacing: 2px;
}

.metric-value {
    color: white;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.stButton>button {
    background: linear-gradient(90deg,#426DFF,#8855E8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton>button:hover {
    border: 1px solid #A9C3FF;
    color: white;
}

h1,h2,h3 {
    color: #F5F7FF;
}

[data-testid="stMetric"] {
    background: #192345;
    border: 1px solid #394A83;
    padding: 15px;
    border-radius: 12px;
}

footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_encoder():
    if not ENCODER_PATH.exists():
        return None
    return joblib.load(ENCODER_PATH)


df = load_data()
model = load_model()
label_encoder = load_encoder()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("""
<h1 style="font-family:Orbitron;color:#9AB9FF;">
ASTROMIND
</h1>
<p style="letter-spacing:3px;color:#A7B8ED;">
ARTIFICIAL INTELLIGENCE
</p>
<hr>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Home Dashboard",
        "🔭 Planet Explorer",
        "🤖 AI Prediction",
        "📊 Data Analytics",
        "🧠 Model Performance",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### SYSTEM OVERVIEW")
st.sidebar.write("AI-powered Exoplanet Classification")
st.sidebar.markdown("### MODEL DETAILS")
st.sidebar.write("Algorithm: XGBoost")
st.sidebar.write("Dataset: 6,476 Exoplanets")
st.sidebar.write("Test Accuracy: 91.59%")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def predict_planet(input_df):
    if model is None:
        raise FileNotFoundError("XGBoost model not found.")

    prediction = model.predict(input_df)[0]

    if label_encoder is not None:
        try:
            if isinstance(prediction, (int, np.integer)):
                prediction = label_encoder.inverse_transform(
                    [int(prediction)]
                )[0]
        except (ValueError, TypeError):
            pass

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]

    if probabilities is not None and label_encoder is not None:
        try:
            classes = label_encoder.inverse_transform(
                model.classes_.astype(int)
            )
        except (ValueError, TypeError, AttributeError):
            classes = getattr(model, "classes_", [])

    elif probabilities is not None:
        classes = getattr(model, "classes_", [])

    else:
        classes = []

    return prediction, probabilities, classes


# ==========================================
# HOME DASHBOARD
# ==========================================

if page == "🏠 Home Dashboard":

    st.markdown("""
    <div class="hero">
        <p>✦ EXOPLANET INTELLIGENCE SYSTEM</p>
        <h1>ASTROMIND AI</h1>
        <p>
        Explore distant worlds. Decode planetary data.
        Predict exoplanet categories using Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">SYSTEM SNAPSHOT</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("AI ALGORITHM", "XGBoost")

    with c2:
        metric_card(
            "DATASET SIZE",
            f"{len(df):,}" if df is not None else "6,476"
        )

    with c3:
        metric_card("MODEL ACCURACY", "91.59%")

    st.markdown('<div class="section-title">EXPLORE THE UNIVERSE</div>',
                unsafe_allow_html=True)

    st.write(
        "AstroMind AI uses machine learning to classify "
        "exoplanets using planetary and host-star measurements."
    )

    if df is not None:

        left, right = st.columns(2)

        with left:
            st.subheader("Planet Category Distribution")

            if "planet_size_category" in df.columns:
                counts = df["planet_size_category"].value_counts()

                fig = px.pie(
                    values=counts.values,
                    names=counts.index,
                    hole=0.55
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(fig, use_container_width=True)

        with right:
            st.subheader("Discovery Methods")

            counts = df["discoverymethod"].value_counts().head(8)

            fig = px.bar(
                x=counts.values,
                y=counts.index,
                orientation="h",
                labels={"x": "Planets", "y": "Method"}
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(fig, use_container_width=True)


# ==========================================
# PLANET EXPLORER
# ==========================================

elif page == "🔭 Planet Explorer":

    st.title("🔭 EXOPLANET EXPLORER")
    st.write("Explore the available exoplanet dataset.")

    if df is None:
        st.error("Dataset not found.")
    else:
        search = st.text_input("Search Planet Name")

        categories = ["All"]

        if "planet_size_category" in df.columns:
            categories += sorted(
                df["planet_size_category"].dropna().unique().tolist()
            )

        selected_category = st.selectbox(
            "Planet Category",
            categories
        )

        filtered = df.copy()

        if search:
            filtered = filtered[
                filtered["pl_name"].str.contains(
                    search, case=False, na=False
                )
            ]

        if selected_category != "All":
            filtered = filtered[
                filtered["planet_size_category"] == selected_category
            ]

        st.metric("Matching Exoplanets", len(filtered))

        display_cols = [
            c for c in [
                "pl_name", "planet_size_category",
                "pl_orbper", "pl_rade", "pl_bmasse",
                "pl_eqt", "discoverymethod", "disc_year"
            ] if c in filtered.columns
        ]

        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# AI PREDICTION
# ==========================================

elif page == "🤖 AI Prediction":

    st.title("🤖 AI EXOPLANET PREDICTION")
    st.write("Enter planetary and host-star measurements.")

    if model is None:
        st.error("Model file not found: models/astromind_xgboost.joblib")

    else:

        with st.form("prediction_form"):

            st.subheader("PLANET INFORMATION")

            col1, col2 = st.columns(2)

            with col1:
                orbital = st.number_input(
                    "Orbital Period (Days)",
                    min_value=0.01,
                    value=20.5
                )

                mass = st.number_input(
                    "Planet Mass (Earth Mass)",
                    min_value=0.01,
                    value=8.5
                )

                temperature = st.number_input(
                    "Planet Equilibrium Temperature (K)",
                    min_value=0.01,
                    value=550.0
                )

            with col2:
                star_temp = st.number_input(
                    "Star Temperature (K)",
                    min_value=0.01,
                    value=5700.0
                )

                star_radius = st.number_input(
                    "Star Radius (Solar Radius)",
                    min_value=0.01,
                    value=1.0
                )

                star_mass = st.number_input(
                    "Star Mass (Solar Mass)",
                    min_value=0.01,
                    value=1.0
                )

                distance = st.number_input(
                    "System Distance (Parsecs)",
                    min_value=0.01,
                    value=100.0
                )

            discovery = st.selectbox(
                "Discovery Method",
                [
                    "Transit",
                    "Radial Velocity",
                    "Microlensing",
                    "Imaging",
                    "Transit Timing Variations",
                    "Eclipse Timing Variations",
                    "Orbital Brightness Modulation",
                    "Astrometry",
                    "Pulsar Timing",
                    "Pulsation Timing Variations",
                    "Disk Kinematics"
                ]
            )

            submitted = st.form_submit_button(
                "🚀 RUN AI PREDICTION"
            )

        if submitted:

            input_df = pd.DataFrame([{
                "pl_orbper": orbital,
                "pl_bmasse": mass,
                "pl_eqt": temperature,
                "st_teff": star_temp,
                "st_rad": star_radius,
                "st_mass": star_mass,
                "sy_dist": distance,
                "discoverymethod": discovery
            }])

            try:
                result, probabilities, classes = predict_planet(input_df)

                st.success("Prediction Completed Successfully!")

                st.markdown("### 🌌 PREDICTED PLANET CATEGORY")

                st.markdown(f"""
                <div class="hero">
                    <h1>{result}</h1>
                    <p>AI Classification Result</p>
                </div>
                """, unsafe_allow_html=True)

                if probabilities is not None and len(classes) == len(probabilities):

                    probability_df = pd.DataFrame({
                        "Planet Category": classes,
                        "Confidence (%)": probabilities * 100
                    }).sort_values(
                        "Confidence (%)", ascending=False
                    )

                    st.subheader("Prediction Confidence")

                    fig = px.bar(
                        probability_df,
                        x="Confidence (%)",
                        y="Planet Category",
                        orientation="h",
                        text=probability_df["Confidence (%)"].map(
                            lambda x: f"{x:.2f}%"
                        )
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Detailed Probability Report")

                    probability_df["Confidence (%)"] = (
                        probability_df["Confidence (%)"].round(2)
                    )

                    st.dataframe(
                        probability_df,
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as e:
                st.error(f"Prediction Error: {e}")
                st.info(
                    "Check that the saved model uses the same "
                    "features and preprocessing as the training pipeline."
                )


# ==========================================
# DATA ANALYTICS
# ==========================================

elif page == "📊 Data Analytics":

    st.title("📊 EXOPLANET DATA ANALYTICS")

    if df is None:
        st.error("Dataset not found.")
    else:

        st.subheader("Dataset Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Records", f"{len(df):,}")
        c2.metric("Total Features", len(df.columns))
        c3.metric("Missing Values", int(df.isnull().sum().sum()))

        if "disc_year" in df.columns:

            st.subheader("Discovery Trends")

            trend = df["disc_year"].value_counts().sort_index()

            fig = px.line(
                x=trend.index,
                y=trend.values,
                markers=True,
                labels={"x": "Discovery Year", "y": "Planets"}
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(fig, use_container_width=True)

        if "pl_rade" in df.columns:

            st.subheader("Planet Radius Distribution")

            fig = px.histogram(
                df,
                x="pl_rade",
                nbins=40,
                labels={"pl_rade": "Planet Radius (Earth Radius)"}
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(fig, use_container_width=True)

        numeric = df.select_dtypes(include=np.number)

        st.subheader("Feature Correlation")

        fig = px.imshow(
            numeric.corr(),
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "🧠 Model Performance":

    st.title("🧠 MODEL PERFORMANCE ANALYSIS")

    c1, c2, c3 = st.columns(3)

    c1.metric("Selected Algorithm", "XGBoost")
    c2.metric("Test Accuracy", "91.59%")
    c3.metric("Training Records", "5,180")

    st.subheader("Model Comparison")

    comparison_path = BASE / "reports" / "model_comparison.csv"

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            comparison,
            x="Model",
            y="Accuracy",
            color="Model",
            title="Model Accuracy Comparison"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

    importance_path = BASE / "reports" / "feature_importance.png"

    if importance_path.exists():
        st.subheader("Feature Importance")
        st.image(str(importance_path), use_container_width=True)

    confusion_path = BASE / "reports" / "confusion_matrix.png"

    if confusion_path.exists():
        st.subheader("Confusion Matrix")
        st.image(str(confusion_path), use_container_width=True)


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "ℹ️ About Project":

    st.title("🌌 ABOUT ASTROMIND AI")

    st.markdown("""
    ## Exoplanet Intelligence System

    AstroMind AI is a machine-learning-based project
    designed to analyse and classify exoplanets using
    planetary and host-star measurements.

    ### PROJECT OBJECTIVES

    - Analyse exoplanet data.
    - Perform data preprocessing and feature engineering.
    - Identify planetary characteristics.
    - Train and evaluate machine learning models.
    - Predict exoplanet categories using XGBoost.

    ### PLANET CATEGORIES

    - Earth-sized
    - Super-Earth
    - Neptune-sized
    - Sub-Neptune
    - Gas Giant

    ### TECHNOLOGIES USED

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Streamlit
    - Plotly
    - Matplotlib

    ### DATA SOURCE

    NASA Exoplanet Archive dataset.

    ### MODEL

    XGBoost Classification Model.

    ### PROJECT NAME

    ASTROMIND AI – Artificial Intelligence for Exoplanet Classification.
    """)

    st.success("Explore the universe through Artificial Intelligence!")


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:20px;color:#91A8E8;">
ASTROMIND AI | EXOPLANET INTELLIGENCE SYSTEM
<br><br>
Powered by Machine Learning and NASA Exoplanet Archive Dataset
</div>
""", unsafe_allow_html=True)
