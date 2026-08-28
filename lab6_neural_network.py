import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# 1. Load Dataset
df = pd.read_csv("iris_svm.csv")

X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = df["target"]

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. ทดลองหลาย Configuration
configs = {
    "16": (16,),
    "32-16": (32, 16),
    "64-32-16": (64, 32, 16)
}

results = {}

for name, layers in configs.items():
    model = MLPClassifier(
        hidden_layer_sizes=layers,
        max_iter=500,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    results[name] = acc

    print(f"{name} Accuracy = {acc:.4f}")

# 5. เปรียบเทียบ Accuracy
plt.bar(results.keys(), results.values())
plt.xlabel("Configuration")
plt.ylabel("Accuracy")
plt.title("Neural Network Comparison")
plt.ylim(0, 1.1)
plt.show()

# 6. ทดลอง Epochs
for epoch in [10, 50, 100]:

    model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        max_iter=epoch,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(f"Epoch {epoch} Accuracy = {acc:.4f}")

# 7. Prediction
new_data = [[5.1, 3.5, 1.4, 0.2]]
new_data = scaler.transform(new_data)

prediction = model.predict(new_data)

print("Prediction =", prediction[0])