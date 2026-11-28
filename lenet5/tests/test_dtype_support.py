
import numpy as np

from initialization import initialize_lenet
from network import lenet_forward, lenet_backward


def cast_params(params, dtype):
    converted = {}

    for layer_name, layer_params in params.items():
        converted[layer_name] = {}

        for name, value in layer_params.items():
            if isinstance(value, list):
                converted[layer_name][name] = [
                    array.astype(dtype) for array in value
                ]
            else:
                converted[layer_name][name] = value.astype(dtype)

    return converted


def check_dtype(dtype):
    params = cast_params(initialize_lenet(seed=42), dtype)

    rng = np.random.default_rng(42)

    image = rng.random((32, 32)).astype(dtype)
    prototypes = rng.normal(
        0.0, 0.1, size=(10, 84)
    ).astype(dtype)

    distances, cache = lenet_forward(image, params, prototypes)

    assert distances.dtype == np.dtype(dtype)

    _, gradients = lenet_backward(
        np.ones(10, dtype=dtype),
        params,
        cache,
    )

    for layer in gradients.values():
        for value in layer.values():
            if isinstance(value, list):
                for array in value:
                    assert array.dtype == np.dtype(dtype)
            else:
                assert value.dtype == np.dtype(dtype)

    print(f"{np.dtype(dtype)} forward/backward passed")


def test_dtype_support():
    check_dtype(np.float32)
    check_dtype(np.float64)


if __name__ == "__main__":
    test_dtype_support()
