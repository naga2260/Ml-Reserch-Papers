
import numpy as np
from lenet_layers import s2_forward, s2_backward

np.random.seed(42)

feature_maps = np.random.randn(2, 4, 4).astype(np.float32)
coefficients = np.array([0.25, 0.35], dtype=np.float32)
biases = np.array([0.05, -0.03], dtype=np.float32)

output = s2_forward(feature_maps, coefficients, biases)
d_output = np.random.randn(*output.shape).astype(np.float32)

# Analytical gradients from backpropagation
d_feature_maps, d_coefficients, d_biases = s2_backward(
    feature_maps, coefficients, biases, d_output
)


# Loss: sum of output multiplied by upstream gradient
def loss():
    result = s2_forward(feature_maps, coefficients, biases)
    return np.sum(result * d_output)


# Numerical gradient using central differences
def numerical_gradient(parameter, epsilon=1e-2):
    gradient = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):
        original = parameter[index]

        parameter[index] = original + epsilon
        loss_plus = loss()

        parameter[index] = original - epsilon
        loss_minus = loss()

        parameter[index] = original

        gradient[index] = (loss_plus - loss_minus) / (2 * epsilon)

    return gradient


num_d_feature_maps = numerical_gradient(feature_maps)
num_d_coefficients = numerical_gradient(coefficients)
num_d_biases = numerical_gradient(biases)


# Compare analytical and numerical gradients
def check_gradient(name, analytical, numerical):
    difference = np.max(np.abs(analytical - numerical))

    print(f"{name} max difference: {difference:.8f}")

    assert np.allclose(
        analytical,
        numerical,
        atol=2e-3,
        rtol=2e-3
    ), f"{name} gradient check failed!"


check_gradient(
    "Input gradient",
    d_feature_maps,
    num_d_feature_maps
)

check_gradient(
    "Coefficient gradient",
    d_coefficients,
    num_d_coefficients
)

check_gradient(
    "Bias gradient",
    d_biases,
    num_d_biases
)

print("\nAll S2 gradient checks passed!")
