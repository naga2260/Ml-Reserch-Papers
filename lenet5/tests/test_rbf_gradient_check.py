
import numpy as np

from lenet_layers import rbf_forward, rbf_backward

np.random.seed(42)

f6_output = np.random.randn(84).astype(np.float32)

prototypes = np.random.choice(
    [-1.0, 1.0],
    size=(10, 84),
).astype(np.float32)

d_output = np.random.randn(10).astype(np.float32)

# Analytical gradient
d_f6 = rbf_backward(
    f6_output,
    prototypes,
    d_output,
)


def loss():
    # Use float64 for more accurate numerical calculations
    inputs = f6_output.astype(np.float64)
    weights = prototypes.astype(np.float64)
    upstream = d_output.astype(np.float64)

    distances = rbf_forward(inputs, weights)

    return np.sum(distances * upstream)


def numerical_gradient(parameter, index, epsilon=1e-2):
    original = parameter[index]

    parameter[index] = original + epsilon
    loss_plus = loss()

    parameter[index] = original - epsilon
    loss_minus = loss()

    parameter[index] = original

    return (loss_plus - loss_minus) / (2 * epsilon)


indices = [0, 20, 50, 83]
differences = []

for index in indices:
    numerical = numerical_gradient(f6_output, index)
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
print("All RBF gradient checks passed!")
