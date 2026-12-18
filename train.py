"""
Fake News Detection - local training & evaluation.
Dataset: Kaggle "Fake and Real News Dataset" -> put Fake.csv and True.csv in ./data/
Run:  python train.py     (or just use the Colab notebook, which does the same thing)
"""
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from utils import clean_text


def load_data() -> pd.DataFrame:
    fake = pd.read_csv("data/Fake.csv"); fake["label"] = 0   # 0 = fake
    real = pd.read_csv("data/True.csv"); real["label"] = 1   # 1 = real
    df = pd.concat([fake, real], ignore_index=True)
    df = df.drop_duplicates(subset="text").dropna(subset=["title", "text"])
    df["content"] = df["title"] + " " + df["text"]
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    df = load_data()
    print("Dataset shape:", df.shape)
    df["clean"] = df["content"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, max_df=0.9)
    Xtr, Xte = tfidf.fit_transform(X_train), tfidf.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42),
    }
    rows, preds = [], {}
    for name, m in models.items():
        m.fit(Xtr, y_train)
        preds[name] = m.predict(Xte)
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_test, preds[name]),
                     "Precision": precision_score(y_test, preds[name]),
                     "Recall": recall_score(y_test, preds[name]),
                     "F1": f1_score(y_test, preds[name])})
    res = pd.DataFrame(rows).set_index("Model").round(4)
    print(res); res.to_csv("results.csv")

    res.plot(kind="bar", figsize=(9, 5), ylim=(0.8, 1.0)); plt.xticks(rotation=0)
    plt.title("Model comparison"); plt.tight_layout(); plt.savefig("model_comparison.png", dpi=150); plt.close()

    best = res["F1"].idxmax()
    print("Best by F1:", best); print(classification_report(y_test, preds[best], target_names=["Fake", "Real"]))
    ConfusionMatrixDisplay(confusion_matrix(y_test, preds[best]), display_labels=["Fake", "Real"]).plot(cmap="Blues")
    plt.title(f"Confusion matrix - {best}"); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

    # Deployment model: Logistic Regression (accurate, tiny file, fast, gives probabilities)
    joblib.dump({"model": models["Logistic Regression"], "tfidf": tfidf, "name": "Logistic Regression"}, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
