
import numpy as np

from initialization import initialize_lenet
from prototypes import build_digit_prototypes
from checkpoint import save_checkpoint, load_checkpoint


def compare_nested(original, restored, path="params"):
    if isinstance(original, dict):
        assert original.keys() == restored.keys()

        for key in original:
            compare_nested(
                original[key],
                restored[key],
                f"{path}.{key}",
            )

    elif isinstance(original, list):
        assert len(original) == len(restored)

        for index, (a, b) in enumerate(zip(original, restored)):
            compare_nested(a, b, f"{path}[{index}]")

    else:
        assert np.array_equal(original, restored), (
            f"Mismatch at {path}"
        )


def test_checkpoint():
    params = initialize_lenet(seed=42)
    prototypes = build_digit_prototypes()

    checkpoint_path = "results/test_checkpoint.npz"

    save_checkpoint(
        checkpoint_path,
        params,
        prototypes,
        epoch=3,
        validation_loss=12.345,
    )

    # Fresh model used as the loading template.
    template = initialize_lenet(seed=999)

    loaded_params, loaded_prototypes, epoch, val_loss = (
        load_checkpoint(checkpoint_path, template)
    )

    compare_nested(params, loaded_params)

    assert np.array_equal(prototypes, loaded_prototypes)
    assert epoch == 3
    assert val_loss == 12.345

    print("Parameter structure preserved!")
    print("All parameter values preserved!")
    print("Prototypes preserved!")
    print("Epoch metadata:", epoch)
    print("Validation loss metadata:", val_loss)

    print("\nCheckpoint test passed!")


if __name__ == "__main__":
    test_checkpoint()
