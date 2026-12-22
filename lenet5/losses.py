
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



def rbf_map_loss(
    distances: np.ndarray,
    label: int,
    j: float = 5.0,
) -> tuple[float, np.ndarray]:
    """
    MAP loss for the RBF output layer with a rubbish-class term.

    distances: (number_of_classes,) squared distances
    label: correct class index
    j: rubbish-class penalty constant

    Returns:
        loss: scalar MAP loss
        d_distances: gradient with respect to RBF distances
    """

    if distances.ndim != 1:
        raise ValueError("distances must be a 1D array")

    if not 0 <= label < distances.shape[0]:
        raise ValueError("label is outside the valid class range")

    if j <= 0:
        raise ValueError("j must be positive")

    # Promote computation to float64 for numerical stability.
    distances = distances.astype(np.float64, copy=False)

    # Log-sum-exp terms: rubbish class + digit classes.
    terms = np.concatenate(
        (
            np.array([-j], dtype=np.float64),
            -distances,
        )
    )

    # Stable log-sum-exp.
    max_term = np.max(terms)

    log_z = max_term + np.log(
        np.sum(np.exp(terms - max_term))
    )

    loss = distances[label] + log_z

    # Probabilities of the digit classes within the denominator.
    probabilities = np.exp(-distances - log_z)

    # Gradient of the MAP loss with respect to distances.
    d_distances = -probabilities

    d_distances[label] += 1.0

    return float(loss), d_distances
