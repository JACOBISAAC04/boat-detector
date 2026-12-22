"""Turn image files into pixels. Evaluation and the service both use this."""

import io

import numpy as np
from PIL import Image, ImageOps

FORMATS = ("JPEG", "PNG", "WEBP", "BMP")
MAX_PIXELS = 64_000_000


class UnsupportedImage(ValueError):
    pass


class ImageTooLarge(ValueError):
    pass


class CorruptImage(ValueError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    """Return a BGR image, turned the right way up if a phone stored it rotated."""
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)  # reads only the header
    except Image.DecompressionBombError as error:
        raise ImageTooLarge(f"The image is over {MAX_PIXELS // 1_000_000} megapixels.") from error
    except Exception as error:
        raise UnsupportedImage(
            "This is not an image we can read. Send a JPEG, PNG, WebP or BMP file."
        ) from error

    if image.width * image.height > MAX_PIXELS:
        raise ImageTooLarge(f"The image is over {MAX_PIXELS // 1_000_000} megapixels.")

    try:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except Exception as error:  # a damaged file can fail in many different ways
        raise CorruptImage("The image is damaged and could not be read.") from error
    return rgb[:, :, ::-1].copy()  # OpenCV wants blue first
