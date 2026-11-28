
import numpy as np

from convolution import conv2d, conv2d_backward


np.random.seed(42)

image = np.random.randn(6, 6).astype(np.float32)

filters = np.random.randn(2, 3, 3).astype(np.float32)

biases = np.zeros(2, dtype=np.float32)

# Forward pass
output = conv2d(image, filters, biases)

# Pretend the next layer sent this gradient
d_output = np.ones_like(output)

# Backward pass
d_image, d_filters, d_biases = conv2d_backward(
    image,
    filters,
    d_output,
)

print("Output shape:", output.shape)
print("d_image shape:", d_image.shape)
print("d_filters shape:", d_filters.shape)
print("d_biases shape:", d_biases.shape)

print("Filter gradient example:", d_filters[0, 0, 0])
print("Bias gradients:", d_biases)

assert d_image.shape == image.shape
assert d_filters.shape == filters.shape
assert d_biases.shape == biases.shape

print("Backward shape tests passed!")
