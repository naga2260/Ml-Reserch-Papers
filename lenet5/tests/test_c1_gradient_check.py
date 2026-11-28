
import numpy as np

from lenet_layers import c1_forward, c1_backward

np.random.seed(42)

image = np.random.randn(32, 32).astype(np.float32)

filters = (
    np.random.randn(6, 5, 5) * 0.1
).astype(np.float32)

biases = np.zeros(6, dtype=np.float32)

d_output = np.random.randn(6, 28, 28).astype(np.float32)

# Analytical gradients
d_image, d_filters, d_biases = c1_backward(
    image, filters, biases, d_output
)


def calculate_loss():
    output = c1_forward(image, filters, biases)

    return float(np.sum(output * d_output, dtype=np.float64))


def numerical_gradient(parameter, index, epsilon=1e-2):
    original = parameter[index]

    parameter[index] = original + epsilon
    loss_plus = calculate_loss()

    parameter[index] = original - epsilon
    loss_minus = calculate_loss()

    parameter[index] = original

    return (loss_plus - loss_minus) / (2 * epsilon)


checks = [
    ("image", image, d_image, (15, 15)),
    ("filter", filters, d_filters, (2, 2, 2)),
    ("bias", biases, d_biases, (3,)),
]

differences = []

for name, parameter, analytical_gradient, index in checks:
    numerical = numerical_gradient(parameter, index)
    analytical = float(analytical_gradient[index])

    difference = abs(numerical - analytical)
    differences.append(difference)

    print(
        f"{name} {index}: "
        f"analytical={analytical:.6f}, "
        f"numerical={numerical:.6f}, "
        f"difference={difference:.8f}"
    )

    assert np.isclose(
        analytical,
        numerical,
        atol=5e-3,
        rtol=5e-3,
    ), f"{name} gradient check failed"


print("\nMaximum difference:", max(differences))
print("C1 numerical gradient checks passed!")
