
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# Dataset and output paths
DATASET_PATH = Path("dataset/RAVDESS")
OUTPUT_PATH = Path("outputs/features.csv")

SAMPLE_RATE = 22050

# RAVDESS emotion labels
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


def extract_features(audio, sr):
    """Extract numerical features from an audio recording."""

    features = []

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=40
    )
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # Chroma
    chroma = librosa.feature.chroma_stft(
        y=audio, sr=sr
    )
    features.extend(np.mean(chroma, axis=1))
    features.extend(np.std(chroma, axis=1))

    # Mel Spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=64
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))

    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(
        y=audio, sr=sr
    )
    features.extend(np.mean(contrast, axis=1))
    features.extend(np.std(contrast, axis=1))

    return np.array(features, dtype=np.float32)


def main():
    if not DATASET_PATH.exists():
        print("ERROR: RAVDESS dataset folder not found!")
        return

    audio_files = list(DATASET_PATH.rglob("*.wav"))

    if not audio_files:
        print("ERROR: No WAV files found in RAVDESS folder!")
        return

    print(f"Found {len(audio_files)} audio files.")

    records = []

    for file_path in tqdm(audio_files, desc="Extracting features"):
        try:
            parts = file_path.stem.split("-")

            if len(parts) != 7:
                continue

            emotion_code = parts[2]
            actor_id = int(parts[6])

            if emotion_code not in EMOTIONS:
                continue

            audio, sr = librosa.load(
                file_path,
                sr=SAMPLE_RATE,
                mono=True
            )

            features = extract_features(audio, sr)

            record = {
                "filename": file_path.name,
                "actor_id": actor_id,
                "emotion": EMOTIONS[emotion_code]
            }

            for index, value in enumerate(features):
                record[f"f_{index}"] = value

            records.append(record)

        except Exception as error:
            print(f"\nError processing {file_path.name}: {error}")

    if not records:
        print("No features extracted. Check your dataset.")
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFEATURE EXTRACTION COMPLETED!")
    print("Total processed files:", len(df))
    print("Dataset shape:", df.shape)
    print("Saved to:", OUTPUT_PATH)

    print("\nEmotion distribution:")
    print(df["emotion"].value_counts())


if __name__ == "__main__":
    main()
