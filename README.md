# Product Category Classifier (TF-IDF + LinearSVC)

Acest proiect construiește un model de învățare automată care sugerează automat categoria corectă pentru un produs nou, folosind doar titlul produsului (`Product Title`). Modelul este gândit pentru un scenariu de e-commerce: mii de produse noi sunt introduse zilnic, iar clasificarea manuală este lentă și predispusă la erori.

Modelul final folosește vectorizare TF-IDF a titlurilor și un clasificator LinearSVC, antrenat pe un set de peste 30.000 de produse.

## 1. Structura proiectului
```text
product-category-classifier/
├── data/
│   └── products.csv                # IMLP4_TASK_03-products.csv
├── notebooks/
│   └── 01_product_category_ml.ipynb
├── models/
│   ├── category_model.pkl          # modelul final salvat
│   └── tfidf_vectorizer.pkl        # vectorizatorul TF-IDF salvat
├── train_model.py                  # script de antrenare + salvare model
├── predict_category.py             # script de testare interactivă
├── requirements.txt
└── README.md
```
## 2. Setul de date

Fișierul `data/products.csv` conține peste 30.000 de produse, fiecare având: [file:24]

- `product ID` – identificator unic;
- `Product Title` – titlul produsului (ex.: „Samsung Galaxy A52 128GB”);
- `Merchant ID` – ID-ul vânzătorului;
- `Category Label` – categoria țintă (ex.: `Mobile Phones`, `Laptops`, `Fridge Freezers`);
- `_Product Code` – cod intern;
- `Number_of_Views` – numărul de vizualizări;
- `Merchant Rating` – ratingul vânzătorului;
- `Listing Date` – data listării.

În acest proiect, modelul folosește ca intrare doar `Product Title` (vectorizat cu TF-IDF) și prezice `Category Label`.

## 3. Instalare

1. Clonează repo-ul:
```bash
git clone https://github.com/LML2007/task3.git
cd task3
```
2. Creează și activează un mediu virtual (opțional, dar recomandat):
```bash
python -m venv venv
venv\Scripts\activate
```

3. Instalează dependențele:
```bash
pip install -r requirements.txt
```
Fișierul `requirements.txt` include, în principal: `pandas`, `scikit-learn`, `joblib`, `seaborn`, `matplotlib`.

## 4. Utilizare rapidă

### 4.1. Antrenarea modelului
```bash
python train_model.py
```
Acest script:

- încarcă `data/products.csv`;
- curăță datele (NaN și spații din numele de coloane); [file:24]
- împarte datele în train/test (80/20, stratificat);
- vectorizează titlurile cu TF-IDF (unigrame + bigrame);
- antrenează un model LinearSVC pe setul de antrenare;
- afișează acuratețea și `classification_report` pe setul de test (`zero_division=0` pentru clasele fără predicții);
- re-antrenează LinearSVC pe întregul set de date;
- salvează:
  - `models/category_model.pkl` – modelul final;
  - `models/tfidf_vectorizer.pkl` – vectorizatorul TF-IDF.

### 4.2. Testarea modelului (interactiv)
```bash
python predict_category.py
```
Flux:

1. Scriptul încarcă modelul și vectorizatorul salvate.
2. Pornește un loop interactiv:
   - introduci titlul unui produs;
   - titlul este transformat cu TF-IDF;
   - modelul prezice categoria și o afișează;
   - tastezi `exit` sau `quit` pentru a ieși.

Exemple de titluri cu categorii așteptate:

- `iphone 7 32gb gold,4,3,Apple iPhone 7 32GB` → `Mobile Phones`
- `olympus e m10 mark iii geh use silber` → `Digital Cameras`
- `kenwood k20mss15 solo` → `Microwaves`
- `bosch wap28390gb 8kg 1400 spin` → `Washing Machines`
- `bosch serie 4 kgv39vl31g` → `Fridge Freezers`
- `smeg sbs8004po` → `Fridge Freezers`

### 4.3. Reluarea analizei

Deschide `notebooks/01_product_category_ml.ipynb` pentru:

- detalii despre curățarea și analiza setului de date;
- ingineria de caracteristici (feature-uri simple din titlu);
- compararea modelelor LogisticRegression, LinearSVC, MultinomialNB;
- justificarea alegerii modelului final.

## 5. Notebook-ul de analiză: 01_product_category_ml.ipynb

Notebook-ul documentează întregul flux:

1. Încărcare și curățare date
   - curățarea numelor de coloane cu `df.columns.str.strip()` (eliminare spații); [file:24]
   - eliminarea rândurilor cu `Product Title` sau `Category Label` lipsă;
   - standardizarea etichetelor de categorie.

2. Explorare și inginerie de caracteristici
   - distribuția categoriilor (`Category Label`);
   - feature-uri simple din titlu: lungimea în caractere, număr de cuvinte, număr de cifre;
   - discuție despre utilitatea acestor feature-uri.

3. Vectorizare text (TF-IDF)
   - împărțirea în train/test (80/20, stratificat);
   - TfidfVectorizer cu `ngram_range=(1, 2)`, `min_df=5`, `max_df=0.95`.

4. Antrenare și comparare modele
   - modele testate: LogisticRegression, LinearSVC, MultinomialNB;
   - metrici: accuracy, classification_report pe toate categoriile;
   - discuție despre clasele foarte rare (`CPU`, `Mobile Phone`, `fridge`) unde toate modelele au metrici zero din cauza suportului redus.

5. Alegerea modelului final
   - LinearSVC are acuratețea cea mai mare pe setul de test (~0.955), ușor peste LogisticRegression (~0.951) și MultinomialNB (~0.934);
   - scoruri bune (precizie/recall/F1) pe categoriile cu volum mare (`Mobile Phones`, `Fridge Freezers`, `Washing Machines`, `TVs` etc.);
   - concluzie: LinearSVC este ales ca model final deoarece oferă cel mai bun compromis între performanță și simplitate pe text + TF-IDF.

6. Re-antrenarea și salvarea modelului
   - re-antrenarea LinearSVC pe întregul set de date;
   - salvarea modelului și a vectorizatorului cu joblib în folderul `models/`.

## 6. Design și limitări

- Modelul este optimizat pentru titluri în stilul setului de date curent (engleză, format „brand + model + specificații”).
- Câteva categorii foarte rare (`CPU`, `Mobile Phone`, `fridge`) au puține exemple și sunt slab reprezentate în metrici; dacă devin importante, este recomandată:
  - colectarea de date suplimentare;
  - agregarea lor în categorii mai mari (ex.: `CPUs`, `Fridges`).
- Pentru îmbunătățiri viitoare se pot explora:
  - tuning pentru TfidfVectorizer (alte n-gramuri, filtrare termeni);
  - alte modele (ex. Random Forest, Gradient Boosting);
  - adăugarea feature-urilor numerice (ex. `Number_of_Views`, `Merchant Rating`) într-un pipeline combinat.
