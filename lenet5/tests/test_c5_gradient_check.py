
import numpy as np

from lenet_layers import c5_forward, c5_backward

np.random.seed(42)

# S4 input
s4_output = np.random.randn(16, 5, 5).astype(np.float32)

# C5 parameters
filters = (
    np.random.randn(120, 16, 5, 5).astype(np.float32) * 0.01
)
biases = np.zeros(120, dtype=np.float32)

# Forward pass
output = c5_forward(s4_output, filters, biases)

# Upstream gradient
d_output = np.random.randn(120).astype(np.float32)

# Analytical gradients
d_s4, d_filters, d_biases = c5_backward(
    s4_output,
    filters,
    biases,
    d_output,
)


def loss():
    prediction = c5_forward(s4_output, filters, biases)
    return np.sum(prediction * d_output)


def numerical_gradient(parameter, index, epsilon=1e-2):
    original = parameter[index]

    parameter[index] = original + epsilon
    loss_plus = loss()

    parameter[index] = original - epsilon
    loss_minus = loss()

    parameter[index] = original

    return (loss_plus - loss_minus) / (2 * epsilon)


def check_gradient(name, parameter, analytical, indices):
    differences = []

    for index in indices:
        numerical = numerical_gradient(parameter, index)
        actual = analytical[index]

        difference = abs(actual - numerical)
        differences.append(difference)

        print(
            f"{name} {index}: "
            f"analytical={actual:.6f}, "
            f"numerical={numerical:.6f}, "
            f"difference={difference:.8f}"
        )

        assert np.isclose(
            actual,
            numerical,
            atol=2e-3,
            rtol=2e-3,
        ), f"{name} gradient check failed at {index}"

    print(f"{name} maximum difference: {max(differences):.8f}\n")


# Check S4 input gradients
check_gradient(
    "S4 input",
    s4_output,
    d_s4,
    [(0, 0, 0), (5, 2, 3), (15, 4, 4)],
)

# Check C5 kernel gradients
check_gradient(
    "C5 filter",
    filters,
    d_filters,
    [(0, 0, 0, 0), (50, 8, 2, 3), (119, 15, 4, 4)],
)

# Check C5 bias gradients
check_gradient(
    "C5 bias",
    biases,
    d_biases,
    [0, 60, 119],
)

print("All C5 gradient checks passed!")
