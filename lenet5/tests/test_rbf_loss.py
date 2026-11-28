
import numpy as np

from losses import rbf_bootstrap_loss


# Ten RBF distances for one sample.
distances = np.array(
    [4.2, 3.1, 5.7, 0.8, 2.9, 6.1, 1.4, 3.8, 2.2, 4.9],
    dtype=np.float32,
)

correct_label = 3

loss, d_distances = rbf_bootstrap_loss(
    distances,
    correct_label,
)

print("RBF distances:", distances)
print("Correct label:", correct_label)
print("Bootstrap loss:", loss)
print("Loss gradient:", d_distances)

# Loss must equal the correct-class distance.
assert np.isclose(loss, distances[correct_label])

# Gradient must have the same shape as the RBF output.
assert d_distances.shape == (10,)

# Only the correct class receives a gradient.
assert d_distances[correct_label] == 1.0

incorrect_gradients = np.delete(
    d_distances,
    correct_label,
)

assert np.all(incorrect_gradients == 0.0)

print("\nRBF bootstrap loss tests passed!")
