
from pathlib import Path

import numpy as np


def _flatten_parameters(value, prefix, output):
    """
    Flatten nested dictionaries and lists into named NumPy arrays.
    """

    if isinstance(value, dict):
        for key, child in value.items():
            _flatten_parameters(
                child,
                f"{prefix}__{key}",
                output,
            )

    elif isinstance(value, list):
        for index, child in enumerate(value):
            _flatten_parameters(
                child,
                f"{prefix}__{index}",
                output,
            )

    else:
        output[prefix] = np.asarray(value)


def _restore_parameters(template, prefix, data):
    """
    Reconstruct the original nested parameter structure
    using an initialized model as the template.
    """

    if isinstance(template, dict):
        return {
            key: _restore_parameters(
                child,
                f"{prefix}__{key}",
                data,
            )
            for key, child in template.items()
        }

    if isinstance(template, list):
        return [
            _restore_parameters(
                child,
                f"{prefix}__{index}",
                data,
            )
            for index, child in enumerate(template)
        ]

    return np.array(data[prefix], copy=True)


def save_checkpoint(
    path,
    params,
    prototypes,
    epoch,
    validation_loss,
):
    """
    Save model parameters, fixed prototypes, and training metadata.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {}

    _flatten_parameters(
        params,
        "params",
        arrays,
    )

    arrays["prototypes"] = np.asarray(prototypes)
    arrays["epoch"] = np.asarray(epoch, dtype=np.int64)
    arrays["validation_loss"] = np.asarray(
        validation_loss,
        dtype=np.float64,
    )

    np.savez_compressed(path, **arrays)


def load_checkpoint(path, parameter_template):
    """
    Load a checkpoint while preserving the original parameter structure.

    Returns:
        params, prototypes, epoch, validation_loss
    """

    with np.load(path, allow_pickle=False) as data:

        params = _restore_parameters(
            parameter_template,
            "params",
            data,
        )

        prototypes = np.array(
            data["prototypes"],
            copy=True,
        )

        epoch = int(data["epoch"])
        validation_loss = float(data["validation_loss"])

    return params, prototypes, epoch, validation_loss
