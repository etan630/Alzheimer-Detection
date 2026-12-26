import argparse
from pathlib import Path

from preprocessing import DATA_DIR

MODEL_PATH = Path(__file__).resolve().parent / "cnn.keras"
IMAGE_PATH = DATA_DIR / "Very mild Dementia" / "OAS1_0003_MR1_mpr-3_158.jpg"


def compute_gradcam(model, image_array, last_conv_layer_name=None, class_idx=None):
    import tensorflow as tf

    if last_conv_layer_name is None:
        last_conv_layer = next(
            (layer for layer in reversed(model.layers) if isinstance(layer, tf.keras.layers.Conv2D)),
            None,
        )
        if last_conv_layer is None:
            raise ValueError("The model must contain a Conv2D layer.")
    else:
        last_conv_layer = model.get_layer(last_conv_layer_name)

    image_tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.outputs[0]],
    )

    with tf.GradientTape() as tape:
        tape.watch(image_tensor)
        conv_outputs, predictions = grad_model(image_tensor, training=False)
        if class_idx is None:
            class_idx = tf.argmax(predictions[0])
        class_output = predictions[:, class_idx]

    grads = tape.gradient(class_output, conv_outputs)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    gradcam = tf.maximum(tf.reduce_sum(weights * conv_outputs[0], axis=-1), 0)
    return tf.math.divide_no_nan(gradcam, tf.reduce_max(gradcam)).numpy()


def main():
    parser = argparse.ArgumentParser(description="Generate a Grad-CAM heatmap for a trained CNN.")
    parser.add_argument("image", nargs="?", type=Path, default=IMAGE_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, help="Save the plot instead of displaying it.")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}. Run 1_CNN.ipynb first.")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    import matplotlib.pyplot as plt
    import tensorflow as tf
    import numpy as np

    model = tf.keras.models.load_model(args.model, compile=False)
    image_size = model.input_shape[1:3]
    img = tf.keras.utils.load_img(args.image, target_size=image_size, color_mode="grayscale")
    image = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)

    # The CNN includes its own 1/255 rescaling layer.
    heatmap = compute_gradcam(model, image)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].set_title("Original Image")
    axes[0].imshow(image.squeeze(), cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].imshow(heatmap, cmap="viridis", vmin=0, vmax=1)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
