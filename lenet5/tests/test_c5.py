
import numpy as np

from lenet_layers import c5_forward, c5_backward

np.random.seed(42)

# Simulated S4 output
s4_output = np.random.randn(16, 5, 5).astype(np.float32)

# Initialize C5 parameters
filters = (
    np.random.randn(120, 16, 5, 5).astype(np.float32) * 0.01
)

biases = np.zeros(120, dtype=np.float32)

# Parameter count
total_parameters = filters.size + biases.size

print("C5 kernel shape:", filters.shape)
print("C5 bias shape:", biases.shape)
print("C5 total parameters:", total_parameters)

# Forward pass
c5_output = c5_forward(s4_output, filters, biases)

# Backward pass
d_output = np.random.randn(*c5_output.shape).astype(np.float32)

d_s4, d_filters, d_biases = c5_backward(
    s4_output,
    filters,
    biases,
    d_output,
)

print("\nS4 input:", s4_output.shape)
print("C5 output:", c5_output.shape)
print("S4 gradient:", d_s4.shape)
print("Filter gradients:", d_filters.shape)
print("Bias gradients:", d_biases.shape)

assert total_parameters == 48120
assert c5_output.shape == (120,)
assert d_s4.shape == (16, 5, 5)
assert d_filters.shape == filters.shape
assert d_biases.shape == biases.shape

assert np.all(np.isfinite(c5_output))
assert np.all(np.isfinite(d_s4))
assert np.all(np.isfinite(d_filters))
assert np.all(np.isfinite(d_biases))

print("\nC5 forward and backward tests passed!")
