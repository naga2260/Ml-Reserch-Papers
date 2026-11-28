
import numpy as np

from convolution import conv2d, conv2d_backward


np.random.seed(42)

# Small test inputs
image = np.random.randn(5, 5).astype(np.float32)

filters = np.random.randn(2, 3, 3).astype(np.float32)

biases = np.random.randn(2).astype(np.float32)

# Forward pass
output = conv2d(image, filters, biases)

# Arbitrary upstream gradient
d_output = np.random.randn(*output.shape).astype(np.float32)


def calculate_loss(x, k, b):
    result = conv2d(x, k, b)
    return np.sum(result * d_output)


# Analytical gradients
d_image, d_filters, d_biases = conv2d_backward(
    image,
    filters,
    d_output,
)


# Numerical gradient for any array
def numerical_gradient(parameter, parameter_type, epsilon=1e-2):

    numerical = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):

        plus = parameter.copy()
        minus = parameter.copy()

        plus[index] += epsilon
        minus[index] -= epsilon

        if parameter_type == "image":
            loss_plus = calculate_loss(plus, filters, biases)
            loss_minus = calculate_loss(minus, filters, biases)

        elif parameter_type == "filters":
            loss_plus = calculate_loss(image, plus, biases)
            loss_minus = calculate_loss(image, minus, biases)

        else:
            loss_plus = calculate_loss(image, filters, plus)
            loss_minus = calculate_loss(image, filters, minus)

        numerical[index] = (
            loss_plus - loss_minus
        ) / (2 * epsilon)

    return numerical


# Calculate numerical gradients
num_image = numerical_gradient(image, "image")
num_filters = numerical_gradient(filters, "filters")
num_biases = numerical_gradient(biases, "biases")


def check_gradient(name, analytical, numerical):

    difference = np.abs(analytical - numerical)

    max_difference = np.max(difference)

    print(f"\n{name}")
    print("Maximum absolute difference:", max_difference)

    passed = np.allclose(
        analytical,
        numerical,
        atol=2e-3,
        rtol=2e-3,
    )

    print("Status:", "PASSED" if passed else "FAILED")

    return passed


results = [
    check_gradient("Image gradient", d_image, num_image),
    check_gradient("Filter gradient", d_filters, num_filters),
    check_gradient("Bias gradient", d_biases, num_biases),
]

print("\nOverall:", "ALL GRADIENTS PASSED" if all(results) else "GRADIENT CHECK FAILED")
