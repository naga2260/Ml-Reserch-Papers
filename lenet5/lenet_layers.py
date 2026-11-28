
import numpy as np

from convolution import conv2d, conv2d_backward


def scaled_tanh(x: np.ndarray) -> np.ndarray:
    """
    Original LeNet-5 scaled tanh activation.
    """
    return 1.7159 * np.tanh((2.0 / 3.0) * x)


def c1_forward(
    image: np.ndarray,
    filters: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """
    LeNet-5 C1 forward pass.

    image:   (32, 32)
    filters: (6, 5, 5)
    biases:  (6,)

    output:  (6, 28, 28)
    """

    # Convolution
    z = conv2d(image, filters, biases)

    # Original LeNet-5 activation
    output = scaled_tanh(z)

    return output


def c1_backward(
    image: np.ndarray,
    filters: np.ndarray,
    biases: np.ndarray,
    d_output: np.ndarray,
):
    """
    Backward pass for LeNet-5 C1.

    image:    (32, 32)
    filters:  (6, 5, 5)
    biases:   (6,)
    d_output: (6, 28, 28)

    Returns:
        d_image:   (32, 32)
        d_filters: (6, 5, 5)
        d_biases:  (6,)
    """

    assert image.shape == (32, 32)
    assert filters.shape == (6, 5, 5)
    assert biases.shape == (6,)
    assert d_output.shape == (6, 28, 28)

    # Reconstruct the pre-activation values.
    z = conv2d(image, filters, biases)

    # Backpropagate through scaled tanh.
    delta = d_output * scaled_tanh_derivative(z)

    # Backpropagate through convolution.
    d_image, d_filters, d_biases = conv2d_backward(
        image,
        filters,
        delta,
    )

    return d_image, d_filters, d_biases



def s2_forward(
    feature_maps: np.ndarray,
    coefficients: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """
    Original LeNet-5 S2 trainable subsampling.

    feature_maps: (6, 28, 28)
    coefficients: (6,)
    biases:       (6,)

    output:       (6, 14, 14)
    """

    num_maps, height, width = feature_maps.shape

    assert height % 2 == 0 and width % 2 == 0
    assert coefficients.shape == (num_maps,)
    assert biases.shape == (num_maps,)

    output = np.zeros(
        (num_maps, height // 2, width // 2),
        dtype=np.result_type(feature_maps, coefficients, biases),
    )

    for c in range(num_maps):

        # Divide the feature map into non-overlapping 2x2 blocks
        blocks = feature_maps[c].reshape(
            height // 2, 2,
            width // 2, 2,
        )

        # Sum each 2x2 block
        block_sums = blocks.sum(axis=(1, 3))

        # Trainable scaling and bias, followed by activation
        output[c] = scaled_tanh(
            coefficients[c] * block_sums + biases[c]
        )

    return output



def scaled_tanh_derivative(x: np.ndarray) -> np.ndarray:
    """
    Derivative of:
    f(x) = 1.7159 * tanh(2x/3)
    """
    t = np.tanh((2.0 / 3.0) * x)

    return 1.7159 * (2.0 / 3.0) * (1.0 - t**2)


def s2_backward(
    feature_maps: np.ndarray,
    coefficients: np.ndarray,
    biases: np.ndarray,
    d_output: np.ndarray,
):
    """
    Backward pass for original LeNet-5 S2.

    Returns:
        d_feature_maps
        d_coefficients
        d_biases
    """

    num_maps, height, width = feature_maps.shape

    output_height = height // 2
    output_width = width // 2

    # Recalculate forward intermediate values
    blocks = feature_maps.reshape(
        num_maps,
        output_height, 2,
        output_width, 2,
    )

    block_sums = blocks.sum(axis=(2, 4))

    z = (
        coefficients[:, None, None] * block_sums
        + biases[:, None, None]
    )

    activation_gradient = scaled_tanh_derivative(z)

    delta = d_output * activation_gradient

    # Gradients for trainable parameters
    d_coefficients = np.sum(
        delta * block_sums,
        axis=(1, 2),
    )

    d_biases = np.sum(
        delta,
        axis=(1, 2),
    )

    compute_dtype = np.result_type(feature_maps, coefficients, biases, d_output)
    # Gradients flowing back to input feature maps
    d_feature_maps = np.zeros_like(
        feature_maps,
        dtype=compute_dtype,
    )

    block_gradients = (
        delta * coefficients[:, None, None]
    )

    # Each 2x2 block receives the same gradient
    d_feature_maps[:, 0::2, 0::2] = block_gradients
    d_feature_maps[:, 0::2, 1::2] = block_gradients
    d_feature_maps[:, 1::2, 0::2] = block_gradients
    d_feature_maps[:, 1::2, 1::2] = block_gradients

    return d_feature_maps, d_coefficients, d_biases


C3_CONNECTIONS = [
    [0, 1, 2],
    [1, 2, 3],
    [2, 3, 4],
    [3, 4, 5],
    [4, 5, 0],
    [5, 0, 1],

    [0, 1, 2, 3],
    [1, 2, 3, 4],
    [2, 3, 4, 5],
    [3, 4, 5, 0],
    [4, 5, 0, 1],
    [5, 0, 1, 2],

    [0, 1, 3, 4],
    [1, 2, 4, 5],
    [0, 2, 3, 5],

    [0, 1, 2, 3, 4, 5],
]


def c3_forward(feature_maps, filters, biases):
    """
    C3 partially connected convolutional layer.

    feature_maps: (6, 14, 14)
    filters: list of 16 arrays
             Each array: (number_of_connections, 5, 5)
    biases: (16,)

    Returns: (16, 10, 10)
    """

    assert feature_maps.shape == (6, 14, 14)
    assert len(filters) == 16
    assert biases.shape == (16,)

    compute_dtype = np.result_type(feature_maps, biases, *filters)

    output = np.zeros((16, 10, 10), dtype=compute_dtype)

    for c3_index, connected_maps in enumerate(C3_CONNECTIONS):

        kernels = filters[c3_index]

        assert kernels.shape == (len(connected_maps), 5, 5)

        # Accumulate convolution results from connected S2 maps.
        z = np.zeros((10, 10), dtype=compute_dtype)

        for kernel_index, s2_index in enumerate(connected_maps):

            # Take one 2D S2 feature map.
            input_map = feature_maps[s2_index]

            # Apply its corresponding 5x5 kernel.
            kernel = kernels[kernel_index:kernel_index + 1]

            convolution_result = conv2d(
                input_map,
                kernel,
                np.zeros(1, dtype=compute_dtype),
            )

            # Add this connection's contribution.
            z += convolution_result[0]

        # One bias per C3 output map, followed by scaled tanh.
        z += biases[c3_index]
        output[c3_index] = scaled_tanh(z)

    return output


def c3_backward(feature_maps, filters, biases, d_output):
    """
    Backward pass for the partially connected C3 layer.

    feature_maps: (6, 14, 14)
    filters: list of 16 arrays
    biases: (16,)
    d_output: (16, 10, 10)

    Returns:
        d_feature_maps: (6, 14, 14)
        d_filters: list matching filters
        d_biases: (16,)
    """

    assert feature_maps.shape == (6, 14, 14)
    assert len(filters) == 16
    assert biases.shape == (16,)
    assert d_output.shape == (16, 10, 10)

    compute_dtype = np.result_type(feature_maps, biases, d_output, *filters)

    d_feature_maps = np.zeros_like(feature_maps, dtype=compute_dtype)

    d_filters = [
        np.zeros_like(kernel_array, dtype=compute_dtype)
        for kernel_array in filters
    ]

    d_biases = np.zeros_like(biases, dtype=compute_dtype)

    for c3_index, connected_maps in enumerate(C3_CONNECTIONS):

        kernels = filters[c3_index]

        # Reconstruct the pre-activation values from the forward pass.
        z = np.zeros((10, 10), dtype=compute_dtype)

        for kernel_index, s2_index in enumerate(connected_maps):

            input_map = feature_maps[s2_index]
            kernel = kernels[kernel_index:kernel_index + 1]

            convolution_result = conv2d(
                input_map,
                kernel,
                np.zeros(1, dtype=compute_dtype),
            )

            z += convolution_result[0]

        z += biases[c3_index]

        # Gradient through the scaled tanh activation.
        delta = d_output[c3_index] * scaled_tanh_derivative(z)

        # One bias per C3 output map.
        d_biases[c3_index] = np.sum(delta)

        # Backpropagate through each connected convolution.
        for kernel_index, s2_index in enumerate(connected_maps):

            input_map = feature_maps[s2_index]
            kernel = kernels[kernel_index:kernel_index + 1]

            d_input, d_kernel, _ = conv2d_backward(
                input_map,
                kernel,
                delta[np.newaxis, :, :],
            )

            # Accumulate because an S2 map can feed multiple C3 maps.
            d_feature_maps[s2_index] += d_input

            d_filters[c3_index][kernel_index] = d_kernel[0]

    return d_feature_maps, d_filters, d_biases


def s4_forward(feature_maps, coefficients, biases):
    """
    S4 trainable subsampling layer.

    Input:  (16, 10, 10)
    Output: (16, 5, 5)
    Parameters: 16 coefficients + 16 biases
    """
    assert feature_maps.shape == (16, 10, 10)

    return s2_forward(feature_maps, coefficients, biases)


def s4_backward(feature_maps, coefficients, biases, d_output):
    """
    Backward pass for S4.

    Returns:
        d_feature_maps: (16, 10, 10)
        d_coefficients: (16,)
        d_biases: (16,)
    """
    assert feature_maps.shape == (16, 10, 10)
    assert d_output.shape == (16, 5, 5)

    return s2_backward(
        feature_maps,
        coefficients,
        biases,
        d_output,
    )



def c5_forward(feature_maps, filters, biases):
    """
    C5 layer of original LeNet-5.

    feature_maps: (16, 5, 5)
    filters: (120, 16, 5, 5)
    biases: (120,)

    Returns: (120,)
    """

    assert feature_maps.shape == (16, 5, 5)
    assert filters.shape == (120, 16, 5, 5)
    assert biases.shape == (120,)

    compute_dtype = np.result_type(feature_maps, filters, biases)
    output = np.zeros(120, dtype=compute_dtype)

    for unit in range(120):

        z = 0.0

        for input_map in range(16):

            result = conv2d(
                feature_maps[input_map],
                filters[unit, input_map][np.newaxis, :, :],
                np.zeros(1, dtype=compute_dtype),
            )

            # Extract the single spatial output.
            z += result[0, 0, 0]

        z += biases[unit]

        output[unit] = scaled_tanh(z)

    return output



def c5_backward(feature_maps, filters, biases, d_output):
    """
    Backward pass for C5.

    feature_maps: (16, 5, 5)
    filters: (120, 16, 5, 5)
    biases: (120,)
    d_output: (120,)

    Returns:
        d_feature_maps: (16, 5, 5)
        d_filters: (120, 16, 5, 5)
        d_biases: (120,)
    """

    assert feature_maps.shape == (16, 5, 5)
    assert filters.shape == (120, 16, 5, 5)
    assert biases.shape == (120,)
    assert d_output.shape == (120,)

    compute_dtype = np.result_type(feature_maps, filters, biases, d_output)

    d_feature_maps = np.zeros_like(feature_maps, dtype=compute_dtype)
    d_filters = np.zeros_like(filters, dtype=compute_dtype)
    d_biases = np.zeros_like(biases, dtype=compute_dtype)

    for unit in range(120):

        # Reconstruct C5 pre-activation.
        z = 0.0

        for input_map in range(16):

            result = conv2d(
                feature_maps[input_map],
                filters[unit, input_map][np.newaxis, :, :],
                np.zeros(1, dtype=compute_dtype),
            )

            z += result[0, 0, 0]

        z += biases[unit]

        # Gradient through scaled tanh.
        delta = d_output[unit] * scaled_tanh_derivative(z)

        d_biases[unit] = delta

        # Backpropagate through each input connection.
        for input_map in range(16):

            input_image = feature_maps[input_map]
            kernel = filters[unit, input_map]

            # Kernel gradient: upstream gradient multiplied by input.
            d_filters[unit, input_map] = delta * input_image

            # Input gradient: upstream gradient multiplied by kernel.
            d_feature_maps[input_map] += delta * kernel

    return d_feature_maps, d_filters, d_biases



def f6_forward(inputs, weights, biases):
    """
    F6 fully connected layer.

    inputs: (120,)
    weights: (84, 120)
    biases: (84,)

    Returns: (84,)
    """

    assert inputs.shape == (120,)
    assert weights.shape == (84, 120)
    assert biases.shape == (84,)

    z = weights @ inputs + biases

    return scaled_tanh(z)


def f6_backward(inputs, weights, biases, d_output):
    """
    Backward pass for F6.

    Returns:
        d_inputs: (120,)
        d_weights: (84, 120)
        d_biases: (84,)
    """

    assert inputs.shape == (120,)
    assert weights.shape == (84, 120)
    assert biases.shape == (84,)
    assert d_output.shape == (84,)

    z = weights @ inputs + biases

    delta = d_output * scaled_tanh_derivative(z)

    d_inputs = weights.T @ delta
    d_weights = np.outer(delta, inputs)
    d_biases = delta.copy()

    return d_inputs, d_weights, d_biases


def rbf_forward(inputs, prototypes):
    """
    Original-style Euclidean RBF output layer.

    inputs: (84,)
    prototypes: (10, 84)

    Returns squared distances: (10,)
    """

    assert inputs.shape == (84,)
    assert prototypes.shape == (10, 84)

    differences = inputs[np.newaxis, :] - prototypes

    distances = np.sum(differences ** 2, axis=1)

    return distances


def rbf_backward(inputs, prototypes, d_output):
    """
    Backward pass through fixed RBF prototypes.

    Returns:
        d_inputs: (84,)

    Prototypes are fixed, so they have no trainable gradients.
    """

    assert inputs.shape == (84,)
    assert prototypes.shape == (10, 84)
    assert d_output.shape == (10,)

    differences = inputs[np.newaxis, :] - prototypes

    d_inputs = 2.0 * np.sum(
        d_output[:, np.newaxis] * differences,
        axis=0,
    )

    return d_inputs



