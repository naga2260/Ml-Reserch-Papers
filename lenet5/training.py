
import numpy as np

from network import lenet_forward, lenet_backward
from losses import rbf_bootstrap_loss
from optimizer import (
    initialize_gradient_buffers,
    accumulate_gradients,
    apply_gradients,
)


def train_batch(
    params,
    prototypes,
    images,
    labels,
    learning_rate,
    loss_function=rbf_bootstrap_loss,
    loss_kwargs=None,
):
    """
    Train the network on one mini-batch using fixed RBF prototypes.

    loss_function:
        Function that accepts (distances, label, **loss_kwargs)
        and returns (loss, distance_gradients).
    """

    batch_size = len(images)

    if batch_size == 0:
        raise ValueError("Cannot train on an empty batch.")

    if len(labels) != batch_size:
        raise ValueError("Images and labels must have equal lengths.")

    if loss_kwargs is None:
        loss_kwargs = {}

    total_gradients = initialize_gradient_buffers(params)
    total_loss = 0.0

    for image, label in zip(images, labels):

        # Forward pass
        distances, cache = lenet_forward(
            image,
            params,
            prototypes,
        )

        # Calculate selected loss
        loss, d_distances = loss_function(
            distances,
            int(label),
            **loss_kwargs,
        )

        # Backward pass
        _, gradients = lenet_backward(
            d_distances,
            params,
            cache,
        )

        # Accumulate gradients
        accumulate_gradients(
            total_gradients,
            gradients,
        )

        total_loss += loss

    # Update parameters once per batch
    apply_gradients(
        params,
        total_gradients,
        learning_rate,
        batch_size,
    )

    return total_loss / batch_size


def train_epoch(
    params,
    prototypes,
    images,
    labels,
    learning_rate,
    batch_size=4,
    seed=42,
    loss_function=rbf_bootstrap_loss,
    loss_kwargs=None,
):
    """
    Train for one epoch using a configurable loss function.
    """

    if len(images) == 0:
        raise ValueError("Cannot train on an empty dataset.")

    if len(labels) != len(images):
        raise ValueError("Images and labels must have equal lengths.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(images))

    total_loss = 0.0

    for start in range(0, len(images), batch_size):

        batch_indices = indices[start:start + batch_size]

        batch_images = images[batch_indices]
        batch_labels = labels[batch_indices]

        batch_loss = train_batch(
            params=params,
            prototypes=prototypes,
            images=batch_images,
            labels=batch_labels,
            learning_rate=learning_rate,
            loss_function=loss_function,
            loss_kwargs=loss_kwargs,
        )

        total_loss += batch_loss * len(batch_images)

    return total_loss / len(images)
