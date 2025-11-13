import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

def generate_gradcam(model, image_tensor, target_layer, target_class=None):
    features, gradients = [], []

    def forward_hook(module, input, output):
        features.append(output)
    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    fwd = target_layer.register_forward_hook(forward_hook)
    bwd = target_layer.register_backward_hook(backward_hook)

    model.eval()
    output = model(image_tensor)
    if target_class is None:
        target_class = output.argmax().item()
    model.zero_grad()
    output[0, target_class].backward()

    grad = gradients[0].detach().cpu().numpy()[0]
    fmap = features[0].detach().cpu().numpy()[0]
    weights = np.mean(grad, axis=(1, 2))
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * fmap[i, :, :]
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (96, 96))
    cam = cam / cam.max()
    fwd.remove(); bwd.remove()
    return cam

def show_gradcam_examples(model, dataframe, transform, img_dir, device, target_layer, num_examples=6):
    sample_ids = dataframe.sample(num_examples)["id"].values
    for img_id in sample_ids:
        img_path = f"{img_dir}/{img_id}.tif"
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)
        cam_map = generate_gradcam(model, img_tensor, target_layer)
        rgb_img = np.array(img) / 255.0
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255
        overlay = (heatmap + rgb_img) / np.max(heatmap + rgb_img)

        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1); plt.imshow(rgb_img); plt.title("Original"); plt.axis("off")
        plt.subplot(1,2,2); plt.imshow(overlay); plt.title("Grad-CAM"); plt.axis("off")
        plt.suptitle(f"Patch ID: {img_id}")
        plt.show()
