"""Extract a sample image from the MNIST zip and save it as a PNG."""
import struct
import zipfile
from PIL import Image
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--index", type=int, default=0, help="Which image to extract (0-9999)")
parser.add_argument("--split", default="t10k", choices=["t10k", "train"], help="Dataset split")
parser.add_argument("--output", default="samples/sample.png", help="Output PNG path")
args = parser.parse_args()

ZIP_PATH = "datasets/mnist-dataset.zip"

with zipfile.ZipFile(ZIP_PATH) as z:
    # Read labels
    with z.open(f"{args.split}-labels.idx1-ubyte") as f:
        magic, n = struct.unpack(">II", f.read(8))
        labels = list(f.read(n))

    # Read images
    with z.open(f"{args.split}-images.idx3-ubyte") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        img_size = rows * cols
        f.read(args.index * img_size)  # skip to the requested image
        pixels = list(f.read(img_size))

label = labels[args.index]
import numpy as np
img = Image.fromarray(np.array(pixels, dtype=np.uint8).reshape(rows, cols), mode="L")
img = img.resize((28, 28))
img.save(args.output)
print(f"Saved image #{args.index} (label: {label}) to {args.output}")
