import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from src.data_loader import NucleiDataset
from src.model_unet import UNet
from src.train_unet import train_one_epoch
from src.evaluate import evaluate, dice_coeff
from src.preprocessing import split_data
from torch.utils.data import DataLoader

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"

train_ids, val_ids = split_data(cfg["base_path"], test_size=0.15)
train_ds = NucleiDataset(cfg["base_path"], train_ids, image_size=cfg["image_size"])
val_ds   = NucleiDataset(cfg["base_path"], val_ids, image_size=cfg["image_size"])

train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

model = UNet().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])

for epoch in range(cfg["epochs"]):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss = evaluate(model, val_loader, criterion, device)
    print(f"Epoch [{epoch+1}/{cfg['epochs']}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

# Evaluate dice score
dice_score = dice_coeff(next(iter(val_loader))[1].to(device),
                        model(next(iter(val_loader))[0].to(device)))
print(f"Final Dice Coefficient: {dice_score:.4f}")

torch.save(model.state_dict(), "results/unet_final.pth")
