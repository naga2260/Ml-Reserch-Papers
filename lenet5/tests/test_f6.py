
import numpy as np

from lenet_layers import f6_forward, f6_backward

np.random.seed(42)

# C5 output
c5_output = np.random.randn(120).astype(np.float32)

# F6 parameters
weights = (
    np.random.randn(84, 120).astype(np.float32) * 0.01
)
biases = np.zeros(84, dtype=np.float32)

# Forward pass
f6_output = f6_forward(c5_output, weights, biases)

# Backward pass
d_output = np.random.randn(84).astype(np.float32)

d_inputs, d_weights, d_biases = f6_backward(
    c5_output,
    weights,
    biases,
    d_output,
)

# Parameter count
total_parameters = weights.size + biases.size

print("C5 input:", c5_output.shape)
print("F6 output:", f6_output.shape)
print("Input gradient:", d_inputs.shape)
print("Weight gradient:", d_weights.shape)
print("Bias gradient:", d_biases.shape)
print("F6 parameters:", total_parameters)

assert f6_output.shape == (84,)
assert d_inputs.shape == (120,)
assert d_weights.shape == (84, 120)
assert d_biases.shape == (84,)
assert total_parameters == 10164

print("\nF6 forward and backward tests passed!")
