import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from src.data_loader import get_dataloaders
from src.model_cnn import build_model
from src.train_cnn import train_model
from src.evaluate import evaluate_model
from src.gradcam import show_gradcam_examples

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"
train_loader, val_loader, train_df, val_df = get_dataloaders(
    cfg["labels_csv"], cfg["train_dir"], batch_size=cfg["batch_size"]
)

model = build_model(device, num_classes=2)
class_counts = train_df["label"].value_counts()
weights = torch.tensor([class_counts[1] / class_counts[0], 1.0], dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)

train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, cfg["epochs"])
model.load_state_dict(torch.load("results/best_resnet18.pth", map_location=device))
evaluate_model(model, val_loader, device)

# Grad-CAM visualization
from torchvision import models
target_layer = model.layer4[-1]
_, val_tf = get_dataloaders(cfg["labels_csv"], cfg["train_dir"], batch_size=cfg["batch_size"])
show_gradcam_examples(model, val_df, val_tf, cfg["train_dir"], device, target_layer, num_examples=6)
