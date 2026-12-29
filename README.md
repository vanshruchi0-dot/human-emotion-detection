# Human Emotion Detection from Voice

## 1. Project Overview
Human Emotion Detection from Voice is a machine learning project that predicts an emotion category from an audio recording.

The system extracts audio features using Librosa and uses machine learning algorithms to classify the recording into one of eight emotion categories.

This is an educational prototype. It cannot reliably determine a person's actual feelings.

## 2. Objectives
- Analyze audio recordings using Python.
- Extract important audio features.
- Train machine learning classification models.
- Compare SVM and Random Forest.
- Predict an emotion category from uploaded audio.
- Display prediction results through a Streamlit web application.

## 3. Technologies Used
- Python
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 4. Dataset
The project uses the RAVDESS Speech Audio dataset.

- Total audio files: 1,440
- Actors: 24
- Emotion categories: 8

### Emotion Categories
1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

Dataset: https://zenodo.org/records/1188976

## 5. Feature Extraction
The system extracts audio features using Librosa:
- MFCC (Mel-Frequency Cepstral Coefficients)
- Chroma
- Mel Spectrogram
- Spectral Contrast

Mean and standard deviation values are calculated to create numerical feature vectors.

## 6. Machine Learning Models
Two classification algorithms are compared:

- Support Vector Machine (SVM)
- Random Forest Classifier

The model with the better macro F1-score is selected and saved for the application.

## 7. Model Results
Results from the current experiment:

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Random Forest | 42.50% | 41.45% |
| SVM | 46.94% | 44.80% |

SVM performed better in this experiment. These results are from the current actor-separated test split and are not a guarantee of performance on new recordings.

## 8. Project Structure
```text
human emotion detection/
├── dataset/
│   └── RAVDESS/
├── models/
│   └── emotion_model.joblib
├── outputs/
│   ├── features.csv
│   ├── model_comparison.csv
│   └── confusion_matrix.png
├── extract_features.py
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## 9. How to Run the Project

### Step 1: Activate the virtual environment
```powershell
.\venv\Scripts\Activate.ps1
```

### Step 2: Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 3: Run the application
```powershell
streamlit run app.py
```

### Step 4: Open the application
Open the local URL displayed in the terminal, usually:
`http://localhost:8501`

Upload an audio recording and click the prediction button.

## 10. Applications
- Educational speech analysis
- Human-computer interaction research
- Speech processing demonstrations
- Machine learning learning projects

## 11. Limitations
- Accuracy is limited by the dataset and model.
- Background noise can affect predictions.
- Speech emotion labels do not represent a person's actual internal feelings.
- The system is not intended for medical, psychological, hiring, or other high-stakes decisions.

## 12. Conclusion
This project demonstrates an end-to-end machine learning workflow for audio classification, including dataset processing, feature extraction, model training, evaluation, and deployment through Streamlit.