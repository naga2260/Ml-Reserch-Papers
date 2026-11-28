
import numpy as np


def conv2d(
    image: np.ndarray,
    filters: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """
    Perform a valid 2D convolution operation.

    image shape:   (H, W)
    filters shape: (num_filters, kernel_height, kernel_width)
    biases shape:  (num_filters,)

    output shape:  (num_filters, H_out, W_out)
    """

    height, width = image.shape

    num_filters, kernel_height, kernel_width = filters.shape

    # Valid convolution: no padding, stride = 1
    output_height = height - kernel_height + 1
    output_width = width - kernel_width + 1

    output = np.zeros(
        (num_filters, output_height, output_width),
        dtype=np.result_type(image, filters, biases),
    )

    for filter_index in range(num_filters):

        kernel = filters[filter_index]
        bias = biases[filter_index]

        for i in range(output_height):
            for j in range(output_width):

                # Select the current image region
                region = image[
                    i : i + kernel_height,
                    j : j + kernel_width,
                ]

                # Multiply corresponding values and sum
                output[filter_index, i, j] = (
                    np.sum(region * kernel) + bias
                )

    return output




def conv2d_backward(
    image: np.ndarray,
    filters: np.ndarray,
    d_output: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Backward pass for valid 2D cross-correlation.

    image:
        (H, W)

    filters:
        (num_filters, kernel_height, kernel_width)

    d_output:
        (num_filters, H_out, W_out)

    Returns:
        d_image
        d_filters
        d_biases
    """

    height, width = image.shape

    num_filters, kernel_height, kernel_width = filters.shape

    output_height = height - kernel_height + 1
    output_width = width - kernel_width + 1

    compute_dtype = np.result_type(image, filters, d_output)

    d_image = np.zeros_like(image, dtype=compute_dtype)
    d_filters = np.zeros_like(filters, dtype=compute_dtype)
    d_biases = np.zeros(num_filters, dtype=compute_dtype)

    for filter_index in range(num_filters):

        kernel = filters[filter_index]

        for i in range(output_height):
            for j in range(output_width):

                gradient = d_output[filter_index, i, j]

                # Corresponding input region
                region = image[
                    i : i + kernel_height,
                    j : j + kernel_width,
                ]

                # Gradient with respect to filter weights
                d_filters[filter_index] += gradient * region

                # Gradient with respect to input pixels
                d_image[
                    i : i + kernel_height,
                    j : j + kernel_width,
                ] += gradient * kernel

                # Gradient with respect to bias
                d_biases[filter_index] += gradient

    return d_image, d_filters, d_biases
