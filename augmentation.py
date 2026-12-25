
import numpy as np
from PIL import Image, ImageFilter

rng = np.random.default_rng(42)


def augment_image(pixels):

    image = Image.fromarray(
        (pixels.reshape(28, 28) * 255)
        .clip(0, 255)
        .astype(np.uint8)
    )

    # Random rotation
    angle = float(rng.uniform(-15, 15))

    image = image.rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        fillcolor=0
    )

    # Random horizontal and vertical shifts
    dx = int(rng.integers(-2, 3))
    dy = int(rng.integers(-2, 3))

    image = image.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, dx, 0, 1, dy),
        fillcolor=0
    )

    # Random stroke thickness
    thickness = rng.random()

    if thickness < 0.2:
        image = image.filter(ImageFilter.MaxFilter(3))

    elif thickness < 0.3:
        thinner = image.filter(ImageFilter.MinFilter(3))

        if np.asarray(thinner).max() > 100:
            image = thinner

    return (
        np.array(image, dtype=np.float32)
        .reshape(784) / 255.0
    )


def augment_dataset(X, y, copies=20):

    images = []
    labels = []

    for image, label in zip(X, y):

        for _ in range(copies):

            images.append(augment_image(image))
            labels.append(label)

    return (
        np.array(images, dtype=np.float32),
        np.array(labels, dtype=int)
    )
