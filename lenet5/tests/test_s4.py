
import numpy as np

from lenet_layers import s4_forward, s4_backward

np.random.seed(42)

# Simulate C3 output
c3_output = np.random.randn(16, 10, 10).astype(np.float32)

# S4 trainable parameters
coefficients = np.full(16, 0.25, dtype=np.float32)
biases = np.zeros(16, dtype=np.float32)

# Forward pass
s4_output = s4_forward(c3_output, coefficients, biases)

# Backward pass with simulated upstream gradients
d_output = np.ones_like(s4_output)

d_input, d_coefficients, d_biases = s4_backward(
    c3_output,
    coefficients,
    biases,
    d_output,
)

# Parameter count
total_parameters = coefficients.size + biases.size

print("C3 input:", c3_output.shape)
print("S4 output:", s4_output.shape)
print("Input gradient:", d_input.shape)
print("Coefficient gradients:", d_coefficients.shape)
print("Bias gradients:", d_biases.shape)
print("S4 parameters:", total_parameters)

assert s4_output.shape == (16, 5, 5)
assert d_input.shape == (16, 10, 10)
assert d_coefficients.shape == (16,)
assert d_biases.shape == (16,)
assert total_parameters == 32

print("\nS4 forward and backward tests passed!")
