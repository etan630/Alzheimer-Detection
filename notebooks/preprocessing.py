from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "Data"
CLASSES = ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very mild Dementia"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def image_paths(data_dir=DATA_DIR):
    """Return image paths and integer labels in the project's class order."""
    data_dir = Path(data_dir)
    paths, labels = [], []
    for label, class_name in enumerate(CLASSES):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset directory: {class_dir}")
        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No images found in {class_dir}")
        paths.extend(str(p) for p in files)
        labels.extend([label] * len(files))
    return paths, labels


def load_images(data_dir=DATA_DIR, image_size=(128, 128), normalize=True):
    """Load flattened grayscale images; image_size is (width, height)."""
    import numpy as np
    from PIL import Image

    paths, labels = image_paths(data_dir)
    dtype = np.float32 if normalize else np.uint8
    images = np.empty((len(paths), image_size[0] * image_size[1]), dtype=dtype)
    for i, path in enumerate(paths):
        try:
            with Image.open(path) as img:
                pixels = np.asarray(img.convert("L").resize(image_size))
            images[i] = pixels.ravel()
        except OSError as exc:
            raise ValueError(f"Could not read image: {path}") from exc
        if normalize:
            images[i] /= 255.0
    return images, np.asarray(labels, dtype=np.int32)
