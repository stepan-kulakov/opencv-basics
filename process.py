import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
MAX_WIDTH = 1000
BLUR_KERNEL = (9, 9)
CANNY_LOW = 100
CANNY_HIGH = 200
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (40, 40)
BOX_COLOR = (0, 255, 0)
BOX_THICKNESS = 3


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read an image from {path}")
    return image


def resize_to_max_width(image: np.ndarray, max_width: int) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    return cv2.resize(image, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)


def to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def blur(gray: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(gray, BLUR_KERNEL, 0)


def detect_edges(blurred: np.ndarray) -> np.ndarray:
    return cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)


def detect_faces(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    cascade_path = Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml"
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if classifier.empty():
        raise RuntimeError(f"Could not load the face model from {cascade_path}")
    found = classifier.detectMultiScale(
        gray,
        scaleFactor=FACE_SCALE_FACTOR,
        minNeighbors=FACE_MIN_NEIGHBORS,
        minSize=FACE_MIN_SIZE,
    )
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in found]


def draw_faces(image: np.ndarray, faces: list[tuple[int, int, int, int]]) -> np.ndarray:
    result = image.copy()
    for x, y, w, h in faces:
        cv2.rectangle(result, (x, y), (x + w, y + h), BOX_COLOR, BOX_THICKNESS)
    return result


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not save the image to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply basic OpenCV operations to an image."
    )
    parser.add_argument("image", type=Path, help="Path to the input image")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Folder for the results (default: the output folder next to the script)",
    )
    args = parser.parse_args()

    try:
        image = resize_to_max_width(load_image(args.image), MAX_WIDTH)
    except ValueError as error:
        parser.error(str(error))

    gray = to_gray(image)
    blurred = blur(gray)
    edges = detect_edges(blurred)
    faces = detect_faces(gray)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_image(args.output_dir / "gray.png", gray)
    save_image(args.output_dir / "blurred.png", blurred)
    save_image(args.output_dir / "edges.png", edges)
    save_image(args.output_dir / "faces.png", draw_faces(image, faces))

    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    print(f"Faces found: {len(faces)}")
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()