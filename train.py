
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from neural_network import NeuralNetwork

# Load dataset
print("Loading MNIST dataset...")

mnist = fetch_openml("mnist_784", version=1, as_frame=False)

X = mnist.data.astype(np.float32) / 255.0
y = mnist.target.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000, random_state=42, stratify=y
)

# Initialize neural network
model = NeuralNetwork()

epochs = 15
batch_size = 128
learning_rate = 0.05

loss_history = []
accuracy_history = []

rng = np.random.default_rng(42)

print("Starting neural network training...")

start_time = time.time()

for epoch in range(epochs):

    indices = rng.permutation(len(X_train))
    total_loss = 0

    for start in range(0, len(X_train), batch_size):

        batch_indices = indices[start:start + batch_size]

        X_batch = X_train[batch_indices]
        y_batch = y_train[batch_indices]

        loss = model.train_batch(
            X_batch, y_batch, learning_rate
        )

        total_loss += loss * len(X_batch)

    avg_loss = total_loss / len(X_train)

    predictions = model.predict(X_train)
    accuracy = np.mean(predictions == y_train) * 100

    loss_history.append(avg_loss)
    accuracy_history.append(accuracy)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {avg_loss:.4f} | "
        f"Training accuracy: {accuracy:.2f}%"
    )

# Final test on unseen images
test_predictions = model.predict(X_test)
test_accuracy = np.mean(test_predictions == y_test) * 100

print(f"\nFinal test accuracy: {test_accuracy:.2f}%")
print(f"Training time: {time.time() - start_time:.2f} seconds")

# Save trained model
np.savez(
    "trained_model.npz",
    W1=model.W1,
    W2=model.W2,
    W3=model.W3,
    b1=model.b1,
    b2=model.b2,
    b3=model.b3
)

print("Trained model saved successfully!")

# Save training history
np.savez(
    "training_history.npz",
    loss=loss_history,
    accuracy=accuracy_history,
    test_accuracy=test_accuracy
)

# Plot training performance
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(range(1, epochs + 1), loss_history)
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True)

axes[1].plot(range(1, epochs + 1), accuracy_history)
axes[1].set_title("Training Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("training_results.png", dpi=150)
plt.close()

print("Training graphs saved successfully!")
