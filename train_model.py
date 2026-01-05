# train_model.py
"""
Script pentru antrenarea și salvarea modelului de clasificare a produselor pe categorii.
Folosește coloanele:
- Product Title  -> X (text)
- Category Label -> y (etichetă)
"""

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


def main():
    data_path = "data/IMLP4_TASK_03-products.csv"
    df = pd.read_csv(data_path)

    # IMPORTANT: curățăm spațiile din numele coloanelor
    df.columns = df.columns.str.strip()

    # acum numele sunt exact "Product Title" și "Category Label"
    df = df[["Product Title", "Category Label"]].rename(
        columns={"Product Title": "title", "Category Label": "category"}
    )

    df = df.dropna(subset=["title", "category"])
    df["category"] = df["category"].astype(str).str.strip()

    X_text = df["title"].astype(str).values
    y = df["category"].values

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_df=0.95,
        min_df=5
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    clf = LinearSVC()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Acuratețe pe setul de test: {acc:.4f}")
    print("\nRaport de clasificare:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Reantrenăm pe toate datele
    X_all = vectorizer.fit_transform(X_text)
    clf.fit(X_all, y)

    os.makedirs("models", exist_ok=True)
    model_path = "models/category_model.pkl"
    vec_path = "models/tfidf_vectorizer.pkl"

    joblib.dump(clf, model_path)
    joblib.dump(vectorizer, vec_path)

    print("\nModel final și vectorizator salvat în folderul 'models'.")


if __name__ == "__main__":
    main()
