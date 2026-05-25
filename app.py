from flask import Flask, render_template, request, jsonify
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

# Хранение предсказаний для графика
graph_points = {
    "actual": list(data["price"]),
    "predicted": list(model.predict(data[['square_feet', 'num_rooms', 'distance_to_city(km)']])),
    "new_points": []
}

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        try:
            size = float(request.form["size"])
            rooms = float(request.form["rooms"])
            distance = float(request.form["distance"])

            features = np.array([[size, rooms, distance]])
            prediction = model.predict(features)[0]

            # Добавляем новую точку для динамического графика
            graph_points["new_points"].append({"size": size, "rooms": rooms,
                                               "distance": distance, "prediction": prediction})

        except ValueError:
            prediction = "Invalid input"

    samples = data.head(10).to_html(classes="table table-striped", index=False)

    return render_template("index.html",
                           prediction=prediction,
                           samples=samples,
                           graph_points=graph_points)

if __name__ == "__main__":
    app.run(debug=True)