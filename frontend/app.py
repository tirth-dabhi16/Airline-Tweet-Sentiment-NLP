import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path 
import joblib
import re

# Page Configuration
st.set_page_config(
    page_title="Airline Sentiment Analysis",
    page_icon="✈️",
    layout="wide"
)

# Custom Background and Styling
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e1b4b,
        #312e81
    );
    color: white;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111827,
        #1e1b4b
    );
}

h1, h2, h3 {
    color: #ffffff !important;
}

p, label {
    color: #e2e8f0 !important;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.15);
}

.stButton > button {
    background: #7c3aed;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 22px;
}

.stButton > button:hover {
    background: #6d28d9;
    color: white;
}

.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# Text Cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Load Model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "tweet_sentiment_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Sidebar
st.sidebar.title("✈️ Airline NLP")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Sentiment Prediction", "Model Performance"]
)

# Home Page
if page == "Home":

    st.title("✈️ Airline Tweet Sentiment Analysis")

    st.markdown(
        "Analyze airline-related tweets using "
        "Natural Language Processing and Machine Learning."
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Tweets", "14,640")
    col2.metric("Sentiment Classes", "3")
    col3.metric("Model Accuracy", "80.84%")

    st.markdown("---")

    st.subheader("Project Overview")

    st.write("""
    This project analyzes customer opinions about airlines
    using NLP techniques and Machine Learning.

    The model classifies tweets into three categories:

    - 🟢 Positive
    - 🟡 Neutral
    - 🔴 Negative
    """)

    st.subheader("Project Workflow")

    st.write("""
    1. Data Collection
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Text Preprocessing
    5. TF-IDF Vectorization
    6. Model Training
    7. Hyperparameter Tuning
    8. Sentiment Prediction
    """)
    
# Sentiment Prediction
elif page == "Sentiment Prediction":

    st.title("💬 Tweet Sentiment Prediction")

    st.write("Enter an airline-related tweet below.")

    tweet = st.text_area(
        "Enter your tweet",
        placeholder="Example: The flight service was amazing!"
    )

    if st.button("Analyze Sentiment", type="primary"):

        if not tweet.strip():

            st.warning("Please enter a tweet.")

        else:

            prediction = model.predict([tweet])[0]

            probabilities = model.predict_proba([tweet])[0]

            confidence = max(probabilities) * 100

            st.markdown("---")
            st.subheader("Prediction Result")

            if prediction == "positive":

                st.success("😊 Positive Sentiment")

            elif prediction == "negative":

                st.error("😞 Negative Sentiment")

            else:

                st.info("😐 Neutral Sentiment")

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

# Model Performance
elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.markdown("### Selected Model: Logistic Regression")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "80.84%")
    col2.metric("Negative Recall", "89%")
    col3.metric("Positive Recall", "75%")

    st.markdown("---")

    col1, col2 = st.columns([1, 1])

    
    # Classification Report
    with col1:

        st.subheader("Classification Report")

        report = pd.DataFrame({
            "Precision": [0.87, 0.66, 0.75],
            "Recall": [0.89, 0.61, 0.75],
            "F1-Score": [0.88, 0.63, 0.75]
        }, index=["Negative", "Neutral", "Positive"])

        st.dataframe(
            report.style
            .format("{:.2f}")
            .set_properties(**{"color":"white"}),
            use_container_width=True 
        )

    
    # Confusion Matrix
    with col2:

        st.subheader("Confusion Matrix")

        cm = [
            [1615, 148, 53],
            [177, 374, 61],
            [69, 45, 344]
        ]

        fig, ax = plt.subplots(figsize=(3, 2))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            annot_kws={"size": 3},
            xticklabels=["Negative", "Neutral", "Positive"],
            yticklabels=["Negative", "Neutral", "Positive"],
            cbar=False,
            linewidth=0.5,
            ax=ax
        )

        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
        ax.set_title("Logistic Regression", fontsize=9)
        ax.tick_params(axis='both', labelsize=7)
        plt.tight_layout(pad=0.5)

        st.pyplot(fig)
        plt.close(fig) 
