import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib

# 1. загрузка dataset
data = pd.read_csv("house_prices_dataset.csv")
print(data.columns)

X = data[['square_feet', 'num_rooms', 'distance_to_city(km)']]
y = data['price']

# 3. разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. обучение модели
model = LinearRegression()
model.fit(X_train, y_train)

# 5. предсказания
predictions = model.predict(X_test)

# 6. accuracy
accuracy = r2_score(y_test, predictions)
print("Accuracy:", accuracy * 100)

# 7. СОХРАНЯЕМ MODEL
joblib.dump(model, "static/model.pkl")

# 8. СОЗДАЁМ ГРАФИК
plt.figure(figsize=(6,5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")

# сохраняем график
plt.savefig("graph.png")

plt.show()