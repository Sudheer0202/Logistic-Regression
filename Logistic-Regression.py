
import numpy as np
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# Input data
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# Create Logistic Regression model
model = LogisticRegression()

# Train the model
model.fit(X, y)

# Make prediction
prediction = model.predict([[4.5]])
probability = model.predict_proba([[4.5]])

print("Prediction:", prediction)
print("Probability:", probability)

# Plot the data
plt.scatter(X, y, color="blue", label="Actual Data")

X_test = np.linspace(1, 8, 100).reshape(-1, 1)
y_prob = model.predict_proba(X_test)[:, 1]

plt.plot(X_test, y_prob, color="red", label="Logistic Regression")
plt.xlabel("Input")
plt.ylabel("Probability")
plt.title("Logistic Regression")
plt.legend()
plt.show()
