
import numpy as np

from lenet_layers import C3_CONNECTIONS, c3_forward, c3_backward

np.random.seed(42)

# Random S2 input
s2_output = np.random.randn(6, 14, 14).astype(np.float32)

# Initialize C3 kernels according to original connectivity
filters = [
    np.random.randn(len(connections), 5, 5).astype(np.float32) * 0.01
    for connections in C3_CONNECTIONS
]

biases = np.zeros(16, dtype=np.float32)

# Forward pass
c3_output = c3_forward(s2_output, filters, biases)

# Simulated upstream gradient
d_output = np.random.randn(*c3_output.shape).astype(np.float32)

# Backward pass
d_s2, d_filters, d_biases = c3_backward(
    s2_output,
    filters,
    biases,
    d_output,
)

print("C3 output:", c3_output.shape)
print("S2 gradient:", d_s2.shape)
print("Number of filter gradients:", len(d_filters))
print("Bias gradient:", d_biases.shape)

assert d_s2.shape == s2_output.shape
assert len(d_filters) == 16
assert d_biases.shape == biases.shape

for index in range(16):
    assert d_filters[index].shape == filters[index].shape

    assert np.all(np.isfinite(d_filters[index]))

assert np.all(np.isfinite(d_s2))
assert np.all(np.isfinite(d_biases))

print("\nC3 backward shape tests passed!")
