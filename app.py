
import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
from uuid import uuid4
from styles import apply_styles
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from neural_network import NeuralNetwork

st.set_page_config(
    page_title="DigitAI",
    layout="wide"
)
apply_styles()



@st.cache_resource
def load_model(filename):
    model = NeuralNetwork()

    with np.load(filename) as weights:
        for name in weights.files:
            setattr(model, name, weights[name])

    return model


original_model = load_model("trained_model.npz")
improved_model = load_model("improved_model.npz")



def preprocess(image_data):

    image = Image.fromarray(
        image_data.astype(np.uint8)
    ).convert("L")

    pixels = np.array(image)
    rows, cols = np.where(pixels > 30)

    if len(rows) == 0:
        return None

    image = image.crop((
        cols.min(),
        rows.min(),
        cols.max() + 1,
        rows.max() + 1
    ))

    # Resize while preserving proportions
    scale = 20 / max(image.size)

    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Place digit in a 28x28 image
    centered = Image.new("L", (28, 28), 0)

    centered.paste(image, (
        (28 - image.width) // 2,
        (28 - image.height) // 2
    ))

    pixels = np.array(centered).astype(np.float32)

    # Calculate center of mass
    y, x = np.indices(pixels.shape)
    total = pixels.sum()

    cx = (x * pixels).sum() / total
    cy = (y * pixels).sum() / total

    shift_x = int(round(13.5 - cx))
    shift_y = int(round(13.5 - cy))

    # Align digit without wrapping pixels
    centered = centered.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, -shift_x, 0, 1, -shift_y),
        fillcolor=0
    )

    return np.array(centered).astype(
        np.float32
    ).reshape(1, 784) / 255.0


st.markdown("""
<div class="hero-label">
    DIGITAI / NEURAL NETWORK LAB
</div>
""", unsafe_allow_html=True)

st.title("Learning beyond the dataset.")

st.markdown("""
<div class="hero-description">
    A neural network built and trained from scratch.
    Explore real-time handwritten digit recognition
    and discover how human feedback and data
    augmentation improve machine learning models.
</div>
""", unsafe_allow_html=True)

with np.load("training_history.npz") as history:
    accuracy = float(history["test_accuracy"])

a, b, c, d = st.columns(4)

a.metric("Original Accuracy", "97.33%")
b.metric("Fine-Tuned Accuracy", "96.93%")
c.metric("Training Images", "60,000")
d.metric("Parameters", "109,386")
st.divider()



left, middle, right = st.columns([1.2, 1, 1])

with left:

    st.header("Draw a digit")

    canvas = st_canvas(
        fill_color="white",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        update_streamlit=True,
        return_image_data=True,
        key="digit_canvas"
    )

    st.caption("Draw any number from 0 to 9.")

processed = None

if canvas.image_data is not None:
    processed = preprocess(canvas.image_data)


def display_prediction(model, heading):

    st.header(heading)

    if processed is None:
        st.info("Waiting for a drawing.")
        return

    probabilities = model.forward(processed)[0]
    prediction = int(np.argmax(probabilities))
    confidence = probabilities[prediction] * 100

    st.metric("Predicted Digit", prediction)
    st.metric("Confidence", f"{confidence:.2f}%")

    chart_data = pd.DataFrame({
        "Digit": [str(i) for i in range(10)],
        "Probability": probabilities
    }).set_index("Digit")

    st.bar_chart(chart_data)


with middle:
    display_prediction(original_model, "Original Model")

with right:
    display_prediction(improved_model, "Fine-Tuned Model")

st.divider()



st.header("Help improve the model")

feedback_dir = Path("feedback")
feedback_dir.mkdir(exist_ok=True)

if canvas.image_data is not None:

    feedback_image = preprocess(canvas.image_data)

    if feedback_image is not None:

        correct_digit = st.selectbox(
            "What is the correct digit?",
            options=list(range(10)),
            index=None,
            placeholder="Select the correct number"
        )

        if st.button(
            "Submit correction",
            disabled=correct_digit is None
        ):
            np.savez(
                feedback_dir / f"{uuid4().hex}.npz",
                image=feedback_image,
                label=correct_digit
            )

            st.success("Training example saved successfully.")

feedback_count = len(list(feedback_dir.glob("*.npz")))

st.metric("Collected Training Examples", feedback_count)

st.divider()


with st.expander("Technical Analysis", expanded=False):

    st.subheader("Model Training Performance")

    st.image("training_results.png")

    st.caption(
        "Training loss and accuracy across 15 epochs."
    )

    st.divider()

    st.subheader("Model Improvement Analysis")

    with np.load("retraining_results.npz") as results:

        comparison = pd.DataFrame({
            "Original Model": [
                float(results["before_mnist"]),
                float(results["before_feedback"])
            ],
            "Fine-Tuned Model": [
                float(results["after_mnist"]),
                float(results["after_feedback"])
            ]
        }, index=[
            "MNIST Accuracy (%)",
            "Handwriting Feedback Accuracy (%)"
        ])
        st.bar_chart(comparison)
        st.dataframe(comparison.round(2))

    st.caption(
        "Evaluated on MNIST test images and a small "
        "handwriting feedback dataset. Further testing "
        "is needed to measure generalization."
    )

    st.divider()

    st.subheader("Confusion Matrix")

    st.write(
        "Compare correct predictions and classification "
        "errors across both neural networks."
    )

    st.image("confusion_matrix.png")

    st.caption(
        "Both models were evaluated on the same "
        "10,000 MNIST test images."
    )

    st.divider()

    st.subheader("Neural Network Architecture")

    st.write(
        "A fully connected neural network implemented "
        "from scratch using NumPy."
    )

    layers = [
        original_model.W1.shape[0],
        original_model.W1.shape[1],
        original_model.W2.shape[1],
        original_model.W3.shape[1]
    ]

    a, b, c, d = st.columns(4)

    a.metric("Input Neurons", layers[0])
    b.metric("Hidden Layer 1", layers[1])
    c.metric("Hidden Layer 2", layers[2])
    d.metric("Output Neurons", layers[3])

    st.graphviz_chart("""
    digraph Network {
        rankdir=LR;
        bgcolor="transparent";

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#151D2E",
            color="#818CF8",
            fontcolor="#E2E8F0"
        ];

        edge [color="#818CF8"];

        A [label="Input Layer"];
        B [label="Hidden Layer 1\\nReLU"];
        C [label="Hidden Layer 2\\nReLU"];
        D [label="Output Layer\\nSoftmax"];

        A -> B -> C -> D;
    }
    """)

    st.subheader("How does the AI work?")

    st.markdown("""
    - **Forward propagation:** Generates predictions.
    - **Cross-entropy loss:** Measures prediction error.
    - **Backpropagation:** Calculates gradients.
    - **Gradient descent:** Updates weights and biases.
    - **Fine-tuning:** Adapts the model using additional feedback.
    - **Data augmentation:** Creates variations of training images.

    No pretrained models or external AI APIs are used
    for predictions.
    """)
