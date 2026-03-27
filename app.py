from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Пути к модели и данным
model_path = os.path.join("static", "model.pkl")
data_path = os.path.join("house_prices_dataset.csv")

# Загрузка модели и данных
model = joblib.load(model_path)
data = pd.read_csv(data_path)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        try:
            # Получение данных из формы
            size = float(request.form["size"])
            rooms = float(request.form["rooms"])
            distance = float(request.form["distance"])

            # Предсказание
            features = np.array([[size, rooms, distance]])
            prediction = model.predict(features)[0]

        except ValueError:
            prediction = "Invalid input"

    # Показываем первые 10 строк данных
    samples = data.head(10).to_html(classes="table table-striped", index=False)

    return render_template(
        "index.html",
        prediction=prediction,
        samples=samples
    )

if __name__ == "__main__":
    app.run(debug=True)