
import numpy as np

from lenet_layers import s2_forward, s2_backward


np.random.seed(42)

feature_maps = np.random.randn(2, 4, 4).astype(np.float32)

coefficients = np.array([0.25, 0.35], dtype=np.float32)

biases = np.zeros(2, dtype=np.float32)

output = s2_forward(feature_maps, coefficients, biases)

# Simulated gradient from the next layer
d_output = np.ones_like(output)

d_input, d_coefficients, d_biases = s2_backward(
    feature_maps,
    coefficients,
    biases,
    d_output,
)

print("Output shape:", output.shape)
print("Input gradient shape:", d_input.shape)
print("Coefficient gradient shape:", d_coefficients.shape)
print("Bias gradient shape:", d_biases.shape)

assert output.shape == (2, 2, 2)
assert d_input.shape == feature_maps.shape
assert d_coefficients.shape == coefficients.shape
assert d_biases.shape == biases.shape

print("S2 backward shape tests passed!")
