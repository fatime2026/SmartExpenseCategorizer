import joblib

model = joblib.load("models/naive_bayes.pkl")

while True:
    product = input("\nEnter product name (or exit): ")

    if product.lower() == "exit":
        break

    prediction = model.predict([product])[0]

    print("Category:", prediction)