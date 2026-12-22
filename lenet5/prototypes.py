
import numpy as np


# Simple 5x7 digit glyphs.
# These are our initial stylized templates, not the
# exact bitmaps used in the original LeNet paper.

DIGIT_GLYPHS = {
    0: [
        "01110",
        "10001",
        "10011",
        "10101",
        "11001",
        "10001",
        "01110",
    ],
    1: [
        "00100",
        "01100",
        "00100",
        "00100",
        "00100",
        "00100",
        "01110",
    ],
    2: [
        "01110",
        "10001",
        "00001",
        "00010",
        "00100",
        "01000",
        "11111",
    ],
    3: [
        "11110",
        "00001",
        "00001",
        "01110",
        "00001",
        "00001",
        "11110",
    ],
    4: [
        "00010",
        "00110",
        "01010",
        "10010",
        "11111",
        "00010",
        "00010",
    ],
    5: [
        "11111",
        "10000",
        "10000",
        "11110",
        "00001",
        "00001",
        "11110",
    ],
    6: [
        "01110",
        "10000",
        "10000",
        "11110",
        "10001",
        "10001",
        "01110",
    ],
    7: [
        "11111",
        "00001",
        "00010",
        "00100",
        "01000",
        "01000",
        "01000",
    ],
    8: [
        "01110",
        "10001",
        "10001",
        "01110",
        "10001",
        "10001",
        "01110",
    ],
    9: [
        "01110",
        "10001",
        "10001",
        "01111",
        "00001",
        "00001",
        "01110",
    ],
}


def build_digit_prototypes():
    """
    Construct 10 fixed RBF prototypes.

    Returns:
        prototypes: float32 array of shape (10, 84)
    """

    prototypes = []

    for digit in range(10):
        glyph = DIGIT_GLYPHS[digit]

        bitmap = np.array(
            [[int(pixel) for pixel in row] for row in glyph],
            dtype=np.float32,
        )

        # Convert binary pixels:
        # 1 -> +1
        # 0 -> -1
        bitmap = 2.0 * bitmap - 1.0

        # 7x5 -> 7x12 by adding horizontal padding.
        padded = np.pad(
            bitmap,
            ((0, 0), (3, 4)),
            mode="constant",
            constant_values=-1.0,
        )

        assert padded.shape == (7, 12)

        prototypes.append(padded.flatten())

    return np.stack(prototypes).astype(np.float32)
