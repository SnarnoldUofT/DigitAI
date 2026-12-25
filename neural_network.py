
import numpy as np


class NeuralNetwork:

    def __init__(self, input_size=784, hidden1=128,
                 hidden2=64, output_size=10):

        rng = np.random.default_rng(42)

        # Initialize weights
        self.W1 = rng.standard_normal(
            (input_size, hidden1)
        ).astype(np.float32) * np.sqrt(2 / input_size)

        self.W2 = rng.standard_normal(
            (hidden1, hidden2)
        ).astype(np.float32) * np.sqrt(2 / hidden1)

        self.W3 = rng.standard_normal(
            (hidden2, output_size)
        ).astype(np.float32) * np.sqrt(2 / hidden2)

        # Initialize biases
        self.b1 = np.zeros((1, hidden1), dtype=np.float32)
        self.b2 = np.zeros((1, hidden2), dtype=np.float32)
        self.b3 = np.zeros((1, output_size), dtype=np.float32)

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, X):

        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.relu(self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.b3
        self.A3 = self.softmax(self.Z3)

        return self.A3

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)


    def compute_loss(self, y, predictions):
        m = len(y)
        correct_probs = predictions[np.arange(m), y]
        return -np.mean(np.log(correct_probs + 1e-10))

    def backward(self, X, y, learning_rate=0.01):

        m = X.shape[0]

        # Output layer gradients
        dZ3 = self.A3.copy()
        dZ3[np.arange(m), y] -= 1
        dZ3 /= m

        dW3 = self.A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        # Second hidden layer gradients
        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (self.Z2 > 0)

        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # First hidden layer gradients
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Gradient descent
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

        self.W3 -= learning_rate * dW3
        self.b3 -= learning_rate * db3

    def train_batch(self, X, y, learning_rate=0.01):
        predictions = self.forward(X)
        loss = self.compute_loss(y, predictions)
        self.backward(X, y, learning_rate)
        return loss
