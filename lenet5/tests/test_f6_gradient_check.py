import numpy as np

from lenet_layers import f6_forward, f6_backward

np.random.seed(42)

# Generate C5 input
c5_output = np.random.randn(120).astype(np.float32)

# Initialize F6 parameters
weights = (
    np.random.randn(84, 120).astype(np.float32) * 0.01
)
biases = np.zeros(84, dtype=np.float32)

# Forward pass
output = f6_forward(c5_output, weights, biases)

# Upstream gradient
d_output = np.random.randn(84).astype(np.float32)

# Analytical gradients
d_inputs, d_weights, d_biases = f6_backward(
    c5_output,
    weights,
    biases,
    d_output,
)


def loss():
    prediction = f6_forward(c5_output, weights, biases)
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


# Check selected elements
check_gradient(
    "C5 input",
    c5_output,
    d_inputs,
    [0, 50, 119],
)

check_gradient(
    "F6 weights",
    weights,
    d_weights,
    [(0, 0), (40, 60), (83, 119)],
)

check_gradient(
    "F6 biases",
    biases,
    d_biases,
    [0, 40, 83],
)

print("All F6 gradient checks passed!")