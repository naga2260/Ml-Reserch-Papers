
import numpy as np


def rbf_bootstrap_loss(
    distances: np.ndarray,
    label: int,
) -> tuple[float, np.ndarray]:
    """
    Bootstrap loss for the LeNet-5 RBF output.

    distances: (number_of_classes,)
    label:     correct class index

    Returns:
        loss: scalar
        d_distances: gradient with respect to RBF distances
    """

    if distances.ndim != 1:
        raise ValueError("distances must be a 1D array")

    if not 0 <= label < distances.shape[0]:
        raise ValueError("label is outside the valid class range")

    # Bootstrap objective:
    # minimize the distance to the correct-class prototype.
    loss = float(distances[label])

    # d(loss) / d(distances)
    d_distances = np.zeros_like(distances)
    d_distances[label] = 1.0

    return loss, d_distances
