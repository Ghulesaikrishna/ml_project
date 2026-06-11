import os
import pickle
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# Load sample dataset
data = load_iris()

X = data.data
y = data.target

# Train model
model = RandomForestClassifier()

model.fit(X, y)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
with open("models/random_forest.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully")