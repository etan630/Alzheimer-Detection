import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

from preprocessing import CLASSES, DATA_DIR, image_paths


def installed(*modules):
    return all(importlib.util.find_spec(module) is not None for module in modules)


class DatasetTests(unittest.TestCase):
    def test_repository_dataset(self):
        paths, labels = image_paths(DATA_DIR)
        self.assertEqual(len(paths), len(labels))
        self.assertEqual(set(labels), set(range(len(CLASSES))))

    def test_class_order_and_file_extensions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in reversed(CLASSES):
                folder = root / name
                folder.mkdir()
                (folder / "sample.JPG").touch()
                (folder / ".DS_Store").touch()
            paths, labels = image_paths(root)
            self.assertEqual(labels, list(range(len(CLASSES))))
            self.assertEqual([Path(path).parent.name for path in paths], CLASSES)

    def test_missing_dataset(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                image_paths(tmp)

    @unittest.skipUnless(installed("numpy", "PIL"), "NumPy and Pillow are required")
    def test_image_loading(self):
        import numpy as np
        from PIL import Image
        from preprocessing import load_images

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in CLASSES:
                folder = root / name
                folder.mkdir()
                Image.new("L", (4, 4), 255).save(folder / "sample.png")
            images, labels = load_images(root, (2, 3))
            self.assertEqual(images.shape, (4, 6))
            self.assertEqual(images.dtype, np.float32)
            self.assertTrue(np.all(images == 1.0))
            np.testing.assert_array_equal(labels, range(4))
            raw, _ = load_images(root, (2, 3), normalize=False)
            self.assertEqual(raw.dtype, np.uint8)
            self.assertTrue(np.all(raw == 255))

    @unittest.skipUnless(installed("numpy", "sklearn"), "scikit-learn is required")
    def test_stratified_split(self):
        from preprocessing_svm import split_data

        paths = list(range(100))
        labels = [i % 4 for i in paths]
        train, val, test, y_train, y_val, y_test = split_data(paths, labels)
        self.assertEqual(tuple(map(len, (train, val, test))), (70, 10, 20))
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(val) & set(test))
        self.assertEqual(set(train) | set(val) | set(test), set(paths))
        for split in (y_train, y_val, y_test):
            self.assertEqual(set(split), set(range(4)))


class NotebookTests(unittest.TestCase):
    def test_notebook_code_compiles(self):
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 4)
        for notebook in notebooks:
            data = json.loads(notebook.read_text())
            for i, cell in enumerate(data["cells"]):
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"])
                    code = "\n".join(line for line in code.splitlines() if not line.startswith("%"))
                    with self.subTest(notebook=notebook.name, cell=i):
                        compile(code, f"{notebook.name}:{i}", "exec")

    def test_gradcam_help(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "notebooks/testmodel.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--model", result.stdout)
        self.assertIn("--output", result.stdout)

    @unittest.skipUnless(installed("numpy", "tensorflow"), "TensorFlow is required")
    def test_gradcam_zero_activation(self):
        import numpy as np
        import tensorflow as tf
        from testmodel import compute_gradcam

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(8, 8, 1)),
            tf.keras.layers.Conv2D(2, 3, activation="relu", kernel_initializer="zeros"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(4),
        ])
        heatmap = compute_gradcam(model, np.zeros((1, 8, 8, 1), dtype=np.float32))
        self.assertEqual(heatmap.shape, (6, 6))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertTrue(np.all(heatmap == 0))


if __name__ == "__main__":
    unittest.main()
