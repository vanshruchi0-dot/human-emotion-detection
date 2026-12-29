
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

# File paths
DATA_PATH = Path("outputs/features.csv")
MODEL_PATH = Path("models/emotion_model.joblib")
OUTPUT_PATH = Path("outputs")

# Create folders if missing
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def main():

    # Load extracted features
    print("Loading feature dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)

    # Select input features and target
    feature_columns = [
        col for col in df.columns if col.startswith("f_")
    ]

    X = df[feature_columns]
    y = df["emotion"]
    groups = df["actor_id"]

    # Split by actor so the same actor is not in both sets
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_index, test_index = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nTraining emotions:", sorted(y_train.unique()))
    print("Testing emotions:", sorted(y_test.unique()))

    # Ensure every emotion is represented in both sets
    if set(y_train.unique()) != set(y.unique()):
        raise ValueError("Some emotion classes are missing from training data.")

    if set(y_test.unique()) != set(y.unique()):
        raise ValueError("Some emotion classes are missing from testing data.")

    # Model 1: Random Forest
    random_forest = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    # Model 2: Support Vector Machine
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=10,
            probability=True,
            class_weight="balanced",
            random_state=42
        ))
    ])

    models = {
        "Random Forest": random_forest,
        "SVM": svm
    }

    results = []
    best_model = None
    best_model_name = ""
    best_f1 = -1

    # Train and evaluate
    for name, model in models.items():

        print("\n" + "=" * 45)
        print("Training:", name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        print("\nAccuracy:", round(accuracy, 4))
        print("Macro F1-score:", round(macro_f1, 4))

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro_F1": macro_f1
        })

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_model = model
            best_model_name = name
            best_predictions = predictions

    # Save model comparison
    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUTPUT_PATH / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON:")
    print(results_df.to_string(index=False))

    # Save confusion matrix
    labels = sorted(y.unique())

    cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_PATH / "confusion_matrix.png",
        dpi=300
    )
    plt.close()

    # Save the best model and its feature information
    model_bundle = {
        "model": best_model,
        "feature_columns": feature_columns,
        "best_model_name": best_model_name,
        "classes": best_model.classes_
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print("\n" + "=" * 45)
    print("TRAINING COMPLETED!")
    print("Best model:", best_model_name)
    print("Best Macro F1-score:", round(best_f1, 4))
    print("Model saved to:", MODEL_PATH)
    print("Comparison saved to: outputs/model_comparison.csv")
    print("Confusion matrix saved to: outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
