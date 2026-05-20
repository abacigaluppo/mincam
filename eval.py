import torch
import torchvision.transforms.functional as TF
from PIL import Image
import main
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--file", help="Your file path")
parser.add_argument("--size", help="Your size image")
parser.add_argument("--model", help="Your model")
args = parser.parse_args()

# Load the trained model (use None to pick the latest checkpoint)
model, model_options, train_options, dataset_options = main.load_model(
    args.model, epoch=None
)
model.eval()

# Preprocess your image: grayscale, resize to 28x28, float [0,1]
img = Image.open(args.file).convert("L")
img = TF.resize(img, [int(args.size), int(args.size)])
x = TF.to_tensor(img)        # shape [1, 28, 28], float [0,1]
x = x.squeeze(0).unsqueeze(0)  # shape [1, 28, 28] (batch=1, no channel dim)

device = next(model.parameters()).device
x = x.to(device)

with torch.no_grad():
    output = model(x)
    if train_options["regression_loss"]:
        pred = output.squeeze().item()
        print(f"Predicted value: {pred}")
    else:
        pred = output.argmax(dim=1).item()
        print(f"Predicted class: {pred}")
