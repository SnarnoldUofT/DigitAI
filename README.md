
# DigitAI
**[Try the Live Application](https://sneha-digitai.streamlit.app/)**

A handwritten digit recognition system powered by a neural network built and trained from scratch using NumPy.

DigitAI explores supervised learning, human feedback, fine-tuning and data augmentation without relying on pretrained models or external AI APIs for predictions.

## Features

- Interactive handwritten digit recognition
- Custom neural network implementation
- Real-time predictions and confidence scores
- Side-by-side original and fine-tuned model comparison
- Human feedback collection
- Data augmentation and model fine-tuning
- Training loss and accuracy visualization
- Confusion matrix analysis
- Neural network architecture visualization

## Model Performance

| Metric | Original Model | Fine-Tuned Model |
|---|---:|---:|
| MNIST Test Accuracy | 97.33% | 96.93% |
| Handwriting Feedback Accuracy | 60.00% | 100.00% |

The model was initially trained on 60,000 MNIST images and evaluated on 10,000 test images.

Fine-tuning improved performance on a small handwriting feedback dataset, with a slight reduction in MNIST test accuracy. Further independent testing is required to assess generalization.

## Neural Network Architecture

```mermaid
flowchart LR
    A["Input Layer: 784"] --> B["Hidden Layer: 128"]
    B --> C["Hidden Layer: 64"]
    C --> D["Output Layer: 10"]
```

- Input: 28 × 28 grayscale images
- Hidden layers: ReLU activation
- Output layer: Softmax activation
- Loss function: Cross-entropy
- Optimization: Mini-batch gradient descent
- Training: Backpropagation
- Trainable parameters: 109,386
- Initial training epochs: 15

The neural network's forward propagation, backpropagation and parameter updates are implemented using NumPy.

## Training Performance

![Training Performance](training_results.png)

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Human Feedback Pipeline

```mermaid
flowchart TD
    A[User draws a digit] --> B[Image preprocessing]
    B --> C[Model prediction]
    C --> D[User submits correct label]
    D --> E[Feedback dataset]
    E --> F[Data augmentation]
    F --> G[Model fine-tuning]
    G --> H[Model evaluation]
```

Feedback is collected for subsequent retraining rather than automatically updating the model after every prediction.

## Technologies

- Python
- NumPy
- Streamlit
- Scikit-learn
- Matplotlib
- Pandas
- Pillow
- Graphviz
- MNIST Dataset

## Project Structure

| File | Purpose |
|---|---|
| app.py | Interactive Streamlit application |
| neural_network.py | Neural network implementation |
| train.py | Initial model training |
| retrain.py | Feedback-based fine-tuning |
| augmentation.py | Image data augmentation |
| evaluate.py | Model evaluation |
| styles.py | Custom interface styling |
| trained_model.npz | Original model weights |
| improved_model.npz | Fine-tuned model weights |

## Run Locally

```bash
git clone https://github.com/SnarnoldUofT/DigitAI.git
cd DigitAI

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

streamlit run app.py
```

## Future Improvements

- Larger independent handwriting evaluation dataset
- Convolutional neural network implementation
- Improved handwriting generalization
- Persistent feedback storage
- Automated model versioning

## Author

Sneha Nair

Computer Engineering | University of Toronto
