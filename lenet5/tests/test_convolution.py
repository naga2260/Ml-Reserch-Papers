
import numpy as np

from convolution import conv2d


# A 32x32 image filled with ones
image = np.ones((32, 32), dtype=np.float32)

# One 5x5 filter, also filled with ones
filters = np.ones((1, 5, 5), dtype=np.float32)

# One filter means one bias
biases = np.array([0.0], dtype=np.float32)

output = conv2d(image, filters, biases)

print("Input shape:", image.shape)
print("Filter shape:", filters.shape)
print("Output shape:", output.shape)
print("First output value:", output[0, 0, 0])
print("Last output value:", output[0, -1, -1])

assert output.shape == (1, 28, 28)

# 25 ones multiplied by 25 ones = 25
assert output[0, 0, 0] == 25.0
assert output[0, -1, -1] == 25.0

print("All convolution tests passed!")
