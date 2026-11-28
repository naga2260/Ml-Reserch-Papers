
import numpy as np

from network import forward_propagation, backward_propagation
from losses import mse_loss


def numerical_gradient(
    X, Y, W1, b1, W2, b2, parameter, epsilon=1e-5
):
    """Calculate numerical gradients using central differences."""

    if parameter == "W1":
        param = W1
    elif parameter == "b1":
        param = b1
    elif parameter == "W2":
        param = W2
    elif parameter == "b2":
        param = b2
    else:
        raise ValueError("Unknown parameter")

    numerical_grad = np.zeros_like(param)

    for i in range(param.shape[0]):
        for j in range(param.shape[1]):

            original_value = param[i, j]

            # Increase parameter slightly
            param[i, j] = original_value + epsilon

            _, _, _, A2 = forward_propagation(
                X, W1, b1, W2, b2
            )
            loss_plus = mse_loss(Y, A2)

            # Decrease parameter slightly
            param[i, j] = original_value - epsilon

            _, _, _, A2 = forward_propagation(
                X, W1, b1, W2, b2
            )
            loss_minus = mse_loss(Y, A2)

            # Restore original parameter
            param[i, j] = original_value

            numerical_grad[i, j] = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

    return numerical_grad


def check_gradients():

    X = np.array([[1.0], [0.0]])
    Y = np.array([[1.0]])

    W1 = np.array([
        [0.2, 0.4],
        [0.3, 0.1],
        [0.5, 0.2]
    ])

    b1 = np.array([
        [0.1],
        [0.1],
        [0.1]
    ])

    W2 = np.array([[0.7, 0.2, 0.5]])
    b2 = np.array([[0.1]])

    # Analytical gradients
    _, A1, _, A2 = forward_propagation(
        X, W1, b1, W2, b2
    )

    dW1, db1, dW2, db2 = backward_propagation(
        X, Y, A1, A2, W2
    )

    analytical = {
        "W1": dW1,
        "b1": db1,
        "W2": dW2,
        "b2": db2
    }

    # Numerical gradients
    numerical = {}

    for name in ["W1", "b1", "W2", "b2"]:
        numerical[name] = numerical_gradient(
            X, Y, W1, b1, W2, b2, name
        )

    # Compare
    print("\n========== GRADIENT CHECK ==========")

    for name in analytical:

        difference = np.linalg.norm(
            analytical[name] - numerical[name]
        )

        denominator = (
            np.linalg.norm(analytical[name])
            + np.linalg.norm(numerical[name])
            + 1e-12
        )

        relative_error = difference / denominator

        print(f"\n{name}")
        print("Analytical gradient:")
        print(analytical[name])

        print("Numerical gradient:")
        print(numerical[name])

        print(f"Relative error: {relative_error:.12e}")

        if relative_error < 1e-7:
            print("Status: PASSED")
        else:
            print("Status: CHECK REQUIRED")


if __name__ == "__main__":
    check_gradients()
