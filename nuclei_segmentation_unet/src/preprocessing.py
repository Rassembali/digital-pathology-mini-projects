from sklearn.model_selection import train_test_split
import random
import os

def split_data(base_path, test_size=0.15, seed=42):
    """
    Splits dataset IDs into training and validation sets.
    """
    random.seed(seed)
    image_ids = os.listdir(base_path)
    train_ids, val_ids = train_test_split(image_ids, test_size=test_size, random_state=seed)
    print(f"🧩 Training samples: {len(train_ids)} | 🧪 Validation samples: {len(val_ids)}")
    return train_ids, val_ids
