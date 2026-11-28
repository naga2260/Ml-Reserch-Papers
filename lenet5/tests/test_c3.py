
import numpy as np

from lenet_layers import C3_CONNECTIONS, c3_forward

np.random.seed(42)

# Simulate six S2 feature maps.
s2_output = np.random.randn(6, 14, 14).astype(np.float32)

# Initialize only the kernels used by the original connectivity pattern.
filters = [
    np.random.randn(len(connections), 5, 5).astype(np.float32) * 0.01
    for connections in C3_CONNECTIONS
]

biases = np.zeros(16, dtype=np.float32)

# Count trainable parameters.
kernel_parameters = sum(kernel.size for kernel in filters)
bias_parameters = biases.size
total_parameters = kernel_parameters + bias_parameters

print("Number of C3 maps:", len(filters))
print("Number of convolution connections:", len(C3_CONNECTIONS))
print("Kernel parameters:", kernel_parameters)
print("Bias parameters:", bias_parameters)
print("Total parameters:", total_parameters)

# Forward pass
c3_output = c3_forward(s2_output, filters, biases)

print("\nS2 input shape:", s2_output.shape)
print("C3 output shape:", c3_output.shape)
print("C3 activation minimum:", c3_output.min())
print("C3 activation maximum:", c3_output.max())

assert len(filters) == 16
assert sum(len(c) for c in C3_CONNECTIONS) == 60
assert total_parameters == 1516
assert c3_output.shape == (16, 10, 10)

print("\nC3 forward pass tests passed!")
