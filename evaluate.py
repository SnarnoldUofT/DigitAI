
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from neural_network import NeuralNetwork

print("Loading test dataset...")

mnist = fetch_openml(
    "mnist_784", version=1, as_frame=False
)

X = mnist.data.astype(np.float32) / 255.0
y = mnist.target.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000,
    random_state=42, stratify=y
)

models = {
    "Original Model": "trained_model.npz",
    "Fine-Tuned Model": "improved_model.npz"
}

plt.style.use("dark_background")

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

for ax, (name, filename) in zip(axes, models.items()):

    model = NeuralNetwork()

    with np.load(filename) as weights:
        for key in weights.files:
            setattr(model, key, weights[key])

    predictions = model.predict(X_test)

    matrix = confusion_matrix(
        y_test, predictions, labels=list(range(10))
    )

    ax.imshow(matrix, cmap="Blues")

    ax.set_title(name, fontsize=16)
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("Actual Digit")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    for i in range(10):
        for j in range(10):

            color = (
                "black"
                if matrix[i, j] > matrix.max() / 2
                else "white"
            )

            ax.text(
                j, i, matrix[i, j],
                ha="center", va="center",
                color=color, fontsize=9
            )

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrices saved successfully!")
