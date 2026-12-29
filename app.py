
import streamlit as st
import librosa
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from io import BytesIO
from datetime import datetime

from extract_features import extract_features

# Page configuration
st.set_page_config(
    page_title="Human Emotion Detection",
    page_icon="🎙️",
    layout="wide"
)

# Paths
MODEL_PATH = Path("models/emotion_model.joblib")
HISTORY_PATH = Path("outputs/session_history.csv")

SAMPLE_RATE = 22050

EMOTION_EMOJIS = {
    "neutral": "😐",
    "calm": "😌",
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "fearful": "😨",
    "disgust": "🤢",
    "surprised": "😲"
}

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Application heading
st.title("🎙️ Human Emotion Detection from Voice")

st.write(
    "An AI and Machine Learning application "
    "that estimates emotion categories from speech audio."
)

st.divider()

# Check model
if not MODEL_PATH.exists():
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

try:
    bundle = load_model()
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()

st.success(f"Model loaded successfully: {bundle['best_model_name']}")

# Audio input options
st.subheader("Upload or Record Your Voice")

upload_tab, record_tab = st.tabs(
    ["Upload Audio", "Record Audio"]
)

audio_file = None

with upload_tab:
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "ogg", "flac"]
    )

    if uploaded_file is not None:
        audio_file = uploaded_file

with record_tab:
    recorded_file = st.audio_input("Record your voice")

    if recorded_file is not None:
        audio_file = recorded_file

# Prediction
if audio_file is not None:

    audio_bytes = audio_file.getvalue()

    st.audio(audio_bytes)

    if st.button("Detect Emotion", type="primary"):

        try:
            with st.spinner("Analyzing audio..."):

                # Load audio
                audio, sr = librosa.load(
                    BytesIO(audio_bytes),
                    sr=SAMPLE_RATE,
                    mono=True
                )

                if len(audio) == 0:
                    st.error("The audio recording is empty.")
                    st.stop()

                duration = len(audio) / sr

                if duration < 1:
                    st.warning(
                        "Please provide a recording of at least 1 second."
                    )
                    st.stop()

                # Extract features
                features = extract_features(audio, sr)

                # Prepare model input
                input_data = pd.DataFrame(
                    [features],
                    columns=feature_columns
                )

                # Predict emotion
                prediction = model.predict(input_data)[0]

                probabilities = model.predict_proba(input_data)[0]

                classes = model.classes_

                probability_df = pd.DataFrame({
                    "Emotion": classes,
                    "Model Score (%)": probabilities * 100
                }).sort_values(
                    "Model Score (%)",
                    ascending=False
                )

                # Display prediction
                st.divider()
                st.subheader("Emotion Prediction")

                emoji = EMOTION_EMOJIS.get(
                    prediction, "🎭"
                )

                st.markdown(
                    f"## {emoji} {prediction.upper()}"
                )

                st.caption(
                    "This is the model's predicted category, "
                    "not a confirmed reading of someone's feelings."
                )

                st.metric(
                    "Top model score",
                    f"{probabilities.max() * 100:.2f}%"
                )

                # Display chart
                st.subheader("Emotion Model Scores")

                chart_data = probability_df.set_index(
                    "Emotion"
                )

                st.bar_chart(
                    chart_data["Model Score (%)"]
                )

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Save history
                HISTORY_PATH.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                history_record = pd.DataFrame([{
                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Filename": audio_file.name,
                    "Duration_seconds": round(duration, 2),
                    "Predicted_Emotion": prediction,
                    "Model": bundle["best_model_name"]
                }])

                if HISTORY_PATH.exists():
                    old_history = pd.read_csv(HISTORY_PATH)
                    history = pd.concat(
                        [old_history, history_record],
                        ignore_index=True
                    )
                else:
                    history = history_record

                history.to_csv(
                    HISTORY_PATH,
                    index=False
                )

                st.success("Emotion prediction completed!")

        except Exception as error:
            st.error(f"Audio processing failed: {error}")

# History section
st.divider()
st.subheader("📊 Prediction History")

if HISTORY_PATH.exists():
    history = pd.read_csv(HISTORY_PATH)

    st.dataframe(
        history.tail(20),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Prediction History",
        data=history.to_csv(index=False),
        file_name="emotion_history.csv",
        mime="text/csv"
    )
else:
    st.info("No predictions have been recorded yet.")

# Footer
st.divider()

st.caption(
    "Educational project | Human Emotion Detection using "
    "MFCC, Chroma, Mel Spectrogram, SVM and Random Forest."
)

st.caption(
    "Disclaimer: This model estimates patterns in speech. "
    "It cannot reliably determine a person's actual emotional state."
)
