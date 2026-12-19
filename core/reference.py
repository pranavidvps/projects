from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCES_DIR = PROJECT_ROOT / "references"


def load_reference_image(sign, target_width=260, target_height=190):
    image_path = REFERENCES_DIR / f"{sign.upper()}.jpg"

    print(f"Loading reference image: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"WARNING: Could not load reference image for {sign} at {image_path}")
        return None

    image = cv2.resize(
        image,
        (target_width, target_height)
    )

    print(f"Reference image loaded successfully: {sign}")
    return image