
import numpy as np


def initialize_gradient_buffers(params):
    """
    Create zero-valued gradient buffers matching the parameter structure.
    """
    buffers = {}

    for layer, layer_params in params.items():
        buffers[layer] = {}

        for name, param in layer_params.items():
            if isinstance(param, list):
                buffers[layer][name] = [
                    np.zeros_like(array)
                    for array in param
                ]
            else:
                buffers[layer][name] = np.zeros_like(param)

    return buffers


def accumulate_gradients(total, new):
    """
    Add one sample's gradients to the accumulated batch gradients.
    """
    if total.keys() != new.keys():
        raise ValueError("Gradient layer structures do not match.")

    for layer in total:
        if total[layer].keys() != new[layer].keys():
            raise ValueError(
                f"Gradient parameter structures do not match in {layer}."
            )

        for name in total[layer]:
            total_value = total[layer][name]
            new_value = new[layer][name]

            if isinstance(total_value, list):
                if not isinstance(new_value, list):
                    raise TypeError(f"{layer}.{name} must be a list.")

                if len(total_value) != len(new_value):
                    raise ValueError(
                        f"Gradient list lengths differ in {layer}.{name}."
                    )

                for total_array, new_array in zip(
                    total_value, new_value
                ):
                    if total_array.shape != new_array.shape:
                        raise ValueError(
                            f"Gradient shapes differ in {layer}.{name}."
                        )

                    total_array += new_array

            else:
                if isinstance(new_value, list):
                    raise TypeError(f"{layer}.{name} must be an array.")

                if total_value.shape != new_value.shape:
                    raise ValueError(
                        f"Gradient shapes differ in {layer}.{name}."
                    )

                total_value += new_value

    return total


def apply_gradients(params, gradients, learning_rate, batch_size):
    """
    Apply averaged mini-batch gradients using gradient descent.

    Parameters are updated in place.
    """
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if params.keys() != gradients.keys():
        raise ValueError("Parameter and gradient layers do not match.")

    for layer, layer_params in params.items():
        if layer_params.keys() != gradients[layer].keys():
            raise ValueError(
                f"Parameter and gradient structures differ in {layer}."
            )

        for name, param in layer_params.items():
            gradient = gradients[layer][name]

            if isinstance(param, list):
                if not isinstance(gradient, list):
                    raise TypeError(f"{layer}.{name} must have list gradients.")

                if len(param) != len(gradient):
                    raise ValueError(
                        f"Parameter and gradient list lengths differ in "
                        f"{layer}.{name}."
                    )

                for parameter_array, gradient_array in zip(
                    param, gradient
                ):
                    if parameter_array.shape != gradient_array.shape:
                        raise ValueError(
                            f"Parameter and gradient shapes differ in "
                            f"{layer}.{name}."
                        )

                    parameter_array -= (
                        learning_rate * gradient_array / batch_size
                    )

            else:
                if isinstance(gradient, list):
                    raise TypeError(
                        f"{layer}.{name} must have array gradients."
                    )

                if param.shape != gradient.shape:
                    raise ValueError(
                        f"Parameter and gradient shapes differ in "
                        f"{layer}.{name}."
                    )

                param -= learning_rate * gradient / batch_size

    return params
