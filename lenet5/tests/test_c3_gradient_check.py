
import numpy as np

from lenet_layers import C3_CONNECTIONS, c3_forward, c3_backward

np.random.seed(42)

# Initialize inputs and parameters
s2_output = np.random.randn(6, 14, 14).astype(np.float32)

filters = [
    np.random.randn(len(connections), 5, 5).astype(np.float32) * 0.01
    for connections in C3_CONNECTIONS
]

biases = np.zeros(16, dtype=np.float32)

# Forward pass
output = c3_forward(s2_output, filters, biases)

# Random upstream gradient
d_output = np.random.randn(*output.shape).astype(np.float32)

# Analytical gradients
d_s2, d_filters, d_biases = c3_backward(
    s2_output,
    filters,
    biases,
    d_output,
)


# Define scalar loss
def loss():
    prediction = c3_forward(s2_output, filters, biases)
    return np.sum(prediction * d_output)


# Numerical gradient for one parameter
def numerical_gradient(parameter, index, epsilon=1e-2):
    original = parameter[index]

    parameter[index] = original + epsilon
    loss_plus = loss()

    parameter[index] = original - epsilon
    loss_minus = loss()

    parameter[index] = original

    return (loss_plus - loss_minus) / (2 * epsilon)


# Compare selected analytical and numerical gradients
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


# Check selected S2 input gradients
check_gradient(
    "S2 input",
    s2_output,
    d_s2,
    [(0, 2, 3), (4, 8, 7), (5, 13, 12)],
)

# Check selected C3 kernel gradients
check_gradient(
    "C3 filter 0",
    filters[0],
    d_filters[0],
    [(0, 2, 1), (1, 3, 4)],
)

check_gradient(
    "C3 filter 7",
    filters[7],
    d_filters[7],
    [(2, 3, 4)],
)

check_gradient(
    "C3 filter 15",
    filters[15],
    d_filters[15],
    [(5, 0, 0)],
)

# Check selected bias gradients
check_gradient(
    "C3 biases",
    biases,
    d_biases,
    [0, 7, 15],
)

print("All selected C3 gradient checks passed!")
