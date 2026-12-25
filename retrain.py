
import numpy as np
from pathlib import Path
from augmentation import augment_dataset
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from neural_network import NeuralNetwork

rng = np.random.default_rng(42)

# Load original trained model
model = NeuralNetwork()

with np.load("trained_model.npz") as weights:
    for name in weights.files:
        setattr(model, name, weights[name])

# Load user feedback
files = sorted(Path("feedback").glob("*.npz"))

if len(files) < 10:
    raise SystemExit("Collect at least 10 examples first.")

images = []
labels = []

for file in files:
    with np.load(file) as data:
        images.append(data["image"].reshape(784))
        labels.append(int(data["label"]))

X_feedback = np.array(images, dtype=np.float32)
y_feedback = np.array(labels)

print(f"Loaded {len(files)} feedback examples.")

# Separate feedback for training and evaluation
X_new, X_check, y_new, y_check = train_test_split(
    X_feedback, y_feedback,
    test_size=0.25, random_state=42
)
X_augmented, y_augmented = augment_dataset(
    X_new, y_new, copies=30
)

print(
    f"Generated {len(X_augmented)} "
    "augmented training examples."
)

# Load original MNIST dataset
mnist = fetch_openml(
    "mnist_784", version=1, as_frame=False
)

X = mnist.data.astype(np.float32) / 255.0
y = mnist.target.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000,
    random_state=42, stratify=y
)

# Evaluate original model
before_mnist = np.mean(
    model.predict(X_test) == y_test
) * 100

before_feedback = np.mean(
    model.predict(X_check) == y_check
) * 100

print(f"Original MNIST accuracy: {before_mnist:.2f}%")
print(f"Original feedback accuracy: {before_feedback:.2f}%")

# Fine-tune using original data and feedback
for epoch in range(10):

    indices = rng.choice(
        len(X_train), 5000, replace=False
    )

    X_combined = np.concatenate([
        X_train[indices],
        np.repeat(X_new, 30, axis=0),
        X_augmented
    ])

    y_combined = np.concatenate([
        y_train[indices],
        np.repeat(y_new, 30),
        y_augmented
    ])

    order = rng.permutation(len(X_combined))

    for start in range(0, len(order), 128):

        batch = order[start:start + 128]

        model.train_batch(
            X_combined[batch],
            y_combined[batch],
            learning_rate=0.01
        )

    print(f"Fine-tuning epoch {epoch + 1}/10")

# Evaluate fine-tuned model
after_mnist = np.mean(
    model.predict(X_test) == y_test
) * 100

after_feedback = np.mean(
    model.predict(X_check) == y_check
) * 100

print("\nMODEL COMPARISON")
print(f"MNIST: {before_mnist:.2f}% -> {after_mnist:.2f}%")
print(f"Feedback: {before_feedback:.2f}% -> {after_feedback:.2f}%")

# Save fine-tuned model separately
np.savez(
    "improved_model.npz",
    W1=model.W1,
    W2=model.W2,
    W3=model.W3,
    b1=model.b1,
    b2=model.b2,
    b3=model.b3
)

np.savez(
    "retraining_results.npz",
    before_mnist=before_mnist,
    after_mnist=after_mnist,
    before_feedback=before_feedback,
    after_feedback=after_feedback
)

print("\nFine-tuned model saved successfully!")
