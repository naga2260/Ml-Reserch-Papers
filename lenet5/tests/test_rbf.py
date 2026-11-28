
import numpy as np

from lenet_layers import rbf_forward, rbf_backward

np.random.seed(42)

# F6 output
f6_output = np.random.randn(84).astype(np.float32)

# Ten fixed prototype vectors
prototypes = np.random.choice(
    [-1.0, 1.0],
    size=(10, 84),
).astype(np.float32)

# Forward pass
distances = rbf_forward(f6_output, prototypes)

# Predicted class = smallest distance
predicted_digit = np.argmin(distances)

# Backward pass
d_output = np.random.randn(10).astype(np.float32)

d_f6 = rbf_backward(
    f6_output,
    prototypes,
    d_output,
)

print("F6 input:", f6_output.shape)
print("RBF prototypes:", prototypes.shape)
print("RBF output:", distances.shape)
print("F6 gradient:", d_f6.shape)
print("Predicted digit:", predicted_digit)

assert distances.shape == (10,)
assert d_f6.shape == (84,)
assert np.all(distances >= 0)

print("\nRBF forward and backward tests passed!")
