
import numpy as np

from preprocessing import preprocess_images


# Create two fake 28x28 images
fake_images = np.zeros((2, 28, 28), dtype=np.uint8)

# Put a bright pixel in the first image
fake_images[0, 14, 14] = 255

processed = preprocess_images(fake_images)

print("Original shape:", fake_images.shape)
print("Processed shape:", processed.shape)
print("Processed dtype:", processed.dtype)
print("Pixel range:", processed.min(), processed.max())

# Verify the transformation
assert processed.shape == (2, 1, 32, 32)
assert processed.dtype == np.float32
assert processed.min() >= 0.0
assert processed.max() <= 1.0

# Original center pixel should now be at position (16, 16)
assert processed[0, 0, 16, 16] == 1.0

print("All preprocessing tests passed!")
