#integration of text normalization
from text_normalization import normalize_text

#save
import joblib

import pandas as pd

data = pd.read_csv("dataset/expenses.csv")

print(data.head())
print("Dataset shape:", data.shape)
print("Columns:", data.columns.tolist())

print("\nCategory distribution:")
print(data["Category"].value_counts())

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate descriptions:")
print(data["Description"].duplicated().sum())


#input, output
X = data["Description"]
y = data["Category"]

print("\nInput (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())


#split
from sklearn.model_selection import train_test_split

families = data[["Family_ID", "Category"]].drop_duplicates()

train_families, test_families = train_test_split(
    families,
    test_size=0.2,
    random_state=42,
    stratify=families["Category"]
)

train_mask = data["Family_ID"].isin(train_families["Family_ID"])
test_mask = data["Family_ID"].isin(test_families["Family_ID"])

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training families:", len(train_families))
print("Testing families:", len(test_families))

overlap = set(train_families["Family_ID"]) & set(test_families["Family_ID"])
print("Family overlap:", len(overlap))



#count vectorizer + naive bayes
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

nb_model = Pipeline([
    ("vectorizer", CountVectorizer(preprocessor=normalize_text)),
    ("classifier", MultinomialNB())
])

nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)

nb_accuracy = accuracy_score(y_test, y_pred_nb)

print("\nNaive Bayes Accuracy:", nb_accuracy * 100, "%")


#count vectorizer + logistic regression
from sklearn.linear_model import LogisticRegression

lr_model = Pipeline([
    ("vectorizer", CountVectorizer(preprocessor=normalize_text)),
    ("classifier", LogisticRegression(max_iter=1000))
])

lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, y_pred_lr)

print("\nLogistic Regression Accuracy:", lr_accuracy * 100, "%")



#model evaluation
from sklearn.metrics import classification_report
print("\nNaive Bayes Classification Report:")
print(classification_report(y_test, y_pred_nb, zero_division=0))

print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, y_pred_lr, zero_division=0))


#testing
products = [
    "ПЛАЗМА 300Г",
    "БИМИЛК МЛЕКО",
    "СТОБИ ФЛИПС",
    "МИЛКА ЧОКОЛАДО",
    "АРИЕЛ 3КГ",
    "ФЕРИ 450МЛ",
    "ДОМЕСТОС",
    "КОЛГЕЈТ ПАСТА",
    "БЕКУТАН ШАМПОН",
    "НИВЕА КРЕМ",
    "ПАРАЦЕТАМОЛ",
    "САМСУНГ ГАЛАКСИ",
    "НАЈК ПАТИКИ",
    "ЕВН СТРУЈА",
    "МАКПЕТРОЛ БЕНЗИН",
    "НЕТФЛИКС",
    "УЧЕБНИК МАТЕМАТИКА",
    "КИРИЈА ЗА СТАН",
    "ПАСОШ",
    "ЈСП БИЛЕТ"
]

print("\nPractical product testing:")

for product in products:
    nb_prediction = nb_model.predict([product])[0]
    lr_prediction = lr_model.predict([product])[0]

    print(f"\nProduct: {product}")
    print(f"Naive Bayes: {nb_prediction}")
    print(f"Logistic Regression: {lr_prediction}")


#save models
joblib.dump(nb_model, "models/naive_bayes.pkl")
joblib.dump(lr_model, "models/logistic_regression.pkl")

print("\nBoth models saved successfully!")


#perkohsisht
print("\nParacetamol in training set:")
print(X_train[X_train.apply(normalize_text).str.contains("paracetamol")])

print("\nParacetamol in testing set:")
print(X_test[X_test.apply(normalize_text).str.contains("paracetamol")])