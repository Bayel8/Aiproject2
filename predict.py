import joblib
import numpy as np

model = joblib.load("static/model.pkl")

def get_number(prompt):
    while True:
        try:
            value = float(input(prompt))
            return value
        except ValueError:
            print("Invalid input! Please enter a number.")

print("House Price Prediction")

size = get_number("Enter house size: ")
rooms = get_number("Enter number of rooms: ")
distance = get_number("Enter distance from city: ")

features = np.array([[size, rooms, distance]])

prediction = model.predict(features)

print(f"\nPredicted Price: {prediction[0]:.2f}")