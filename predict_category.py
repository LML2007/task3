# predict_category.py
"""
Script interactiv pentru prezicerea categoriei unui produs pe baza titlului.

Utilizare:
    python predict_category.py
"""

import joblib
import os


def load_artifacts(model_path="models/category_model.pkl",
                   vec_path="models/tfidf_vectorizer.pkl"):
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        raise FileNotFoundError(
            "Modelul sau vectorizatorul nu au fost găsite. "
            "Rulează mai întâi train_model.py."
        )

    clf = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return clf, vectorizer


def main():
    clf, vectorizer = load_artifacts()

    print("=== Product Category Classifier ===")
    print("Introdu titluri de produse pentru a primi categoria prezisă.")
    print("Tastează 'exit' sau 'quit' pentru a ieși.\n")

    while True:
        title = input("Titlu produs: ").strip()
        if title.lower() in ("exit", "quit"):
            print("La revedere!")
            break

        if not title:
            print("Te rog introdu un titlu non-gol.\n")
            continue

        X_vec = vectorizer.transform([title])
        pred = clf.predict(X_vec)[0]
        print(f"→ Categoria prezisă: {pred}\n")


if __name__ == "__main__":
    main()
