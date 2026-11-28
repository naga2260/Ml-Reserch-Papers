
import numpy as np

from lenet_layers import rbf_forward, rbf_backward
from losses import rbf_bootstrap_loss


np.random.seed(42)

f6_output = np.random.randn(84).astype(np.float64)

prototypes = np.random.choice(
    [-1.0, 1.0],
    size=(10, 84),
).astype(np.float64)

correct_label = 4


# Forward pass
distances = rbf_forward(
    f6_output,
    prototypes,
)

# Loss and gradient with respect to RBF output
loss_value, d_distances = rbf_bootstrap_loss(
    distances,
    correct_label,
)

# Backpropagate through RBF
d_f6 = rbf_backward(
    f6_output,
    prototypes,
    d_distances,
)


def calculate_loss():
    distances = rbf_forward(
        f6_output,
        prototypes,
    )

    loss_value, _ = rbf_bootstrap_loss(
        distances,
        correct_label,
    )

    return loss_value


def numerical_gradient(parameter, index, epsilon=1e-2):
    original = parameter[index]

    parameter[index] = original + epsilon
    loss_plus = calculate_loss()

    parameter[index] = original - epsilon
    loss_minus = calculate_loss()

    parameter[index] = original

    return (loss_plus - loss_minus) / (2.0 * epsilon)


indices = [0, 20, 50, 83]

differences = []

for index in indices:
    numerical = numerical_gradient(
        f6_output,
        index,
    )

    analytical = d_f6[index]

    difference = abs(analytical - numerical)
    differences.append(difference)

    print(
        f"F6 input {index}: "
        f"analytical={analytical:.6f}, "
        f"numerical={numerical:.6f}, "
        f"difference={difference:.8f}"
    )

    assert np.isclose(
        analytical,
        numerical,
        atol=2e-3,
        rtol=2e-3,
    ), f"Gradient check failed at index {index}"


print("\nMaximum difference:", max(differences))
print("RBF loss-to-F6 gradient check passed!")
