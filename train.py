import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load dataset
data = pd.read_csv("gestures.csv", header=None)

# Last column is label
X = data.iloc[:, :-1]   # all columns except last
y = data.iloc[:, -1]    # last column

# Train model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# Save model
joblib.dump(model, "gesture_model.pkl")

print("Model trained and saved successfully!")
