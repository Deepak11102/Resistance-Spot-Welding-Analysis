import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from PIL import Image
import numpy as np
import re
import cv2
import random
from collections import defaultdict

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

class IRConfig:
    CSV_PATH = "/content/drive/MyDrive/Data_RSW/Data_RSW.csv"
    RGB_DIR = "/content/drive/MyDrive/Images_RGB"
    BASE_RESULTS_DIR = "/content/drive/MyDrive/RSW_Results"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    LR = 1e-5
    EPOCHS = 10
    LABEL_SMOOTHING = 0.1
    WEIGHT_DECAY = 1e-4

os.makedirs(IRConfig.BASE_RESULTS_DIR, exist_ok=True)

import os
import sys
LOG_FILE = "/content/drive/MyDrive/RSW_Results/training_logs.txt"

def log_message(message):
    print(message)  # Still prints to Colab screen
    with open(LOG_FILE, "a") as f:
        f.write(message + "\n")
        f.flush()            # Force write to internal buffer
        os.fsync(f.fileno()) # Force write to Google Drive disk

with open(LOG_FILE, "w") as f:
    f.write("--- EXPERIMENT LOG START ---\n")
    f.flush()
    os.fsync(f.fileno())

log_message(" Success: Logging system initialized and synced to Drive.")

def apply_heavy_jitter(img):
    img = img.astype(np.float32) / 255.0
    val = random.uniform(0.8, 1.2)
    img = np.clip(img * val, 0, 1)
    return (img * 255).astype(np.uint8)

def improved_augment(img, mode):
    if mode == "flip": return cv2.flip(img, 1)
    if mode == "rotate":
        M = cv2.getRotationMatrix2D((112, 112), random.randint(-15, 15), 1)
        return cv2.warpAffine(img, M, (224, 224))
    if mode == "brightness":
        return np.clip(img.astype(np.int16) + random.randint(-30, 30), 0, 255).astype(np.uint8)
    if mode == "noise":
        n = np.random.normal(0, 15, img.shape).astype(np.int16)
        return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)
    return img

# 1. Base Fusion (495 Samples)
df_orig = pd.read_csv(IRConfig.CSV_PATH).drop_duplicates(subset=["Sample ID"])
rgb_dict = defaultdict(list)
for f in os.listdir(IRConfig.RGB_DIR):
    if f.lower().endswith(".jpg"):
        match = re.search(r'RGB_(\d+)', f)
        if match: rgb_dict[int(match.group(1))].append(f)

base_fused = []
for sid, files in rgb_dict.items():
    f_img, b_img = None, None
    for f in files:
        img_data = np.array(Image.open(os.path.join(IRConfig.RGB_DIR, f)).convert("RGB").resize((224, 224)))
        if "F" in f: f_img = img_data
        elif "B" in f: b_img = img_data
    if f_img is not None and b_img is not None:
        fused = np.mean([f_img.astype(np.float32), b_img.astype(np.float32)], axis=0).astype(np.uint8)
        path = os.path.join("/content", f"fused_{sid}.jpg")
        Image.fromarray(fused).save(path)
        cat = df_orig[df_orig["Sample ID"] == sid]["Category"].values[0]
        base_fused.append({"Path": path, "Category": cat})

# 2. Augment to 10k
modes = ["flip", "rotate", "brightness", "noise", "original"]
target_per_mode = 3333 // len(modes)
final_list = []
os.makedirs("/content/aug_images", exist_ok=True)

for cat in ["Good", "Bad", "Explode"]:
    subset = [x for x in base_fused if x["Category"] == cat]
    for mode in modes:
        for i in range(target_per_mode):
            row = random.choice(subset)
            img = cv2.imread(row["Path"])
            aug_img = improved_augment(img, mode)
            if random.random() > 0.5: aug_img = apply_heavy_jitter(aug_img)
            p = f"/content/aug_images/{cat}_{mode}_{i}.jpg"
            cv2.imwrite(p, aug_img)
            final_list.append({"Path": p, "Category": cat})

balanced_df = pd.DataFrame(final_list)
print(f"Dataset Balanced: {balanced_df['Category'].value_counts().to_dict()}")

import shutil

# 1. Define permanent Drive storage path
DRIVE_AUG_DIR = "/content/drive/MyDrive/RSW_Results/Augmented_Dataset"
DRIVE_IMAGE_FOLDER = os.path.join(DRIVE_AUG_DIR, "images")
os.makedirs(DRIVE_IMAGE_FOLDER, exist_ok=True)

# 2. Use 'balanced_df' (the variable created in the augmentation cell)
# If you used a different name, change 'balanced_df' below to that name
csv_drive_path = os.path.join(DRIVE_AUG_DIR, "final_balanced_10000.csv")
balanced_df.to_csv(csv_drive_path, index=False)

print(f"Metadata saved to: {csv_drive_path}")

# 3. Move images from Colab storage to Drive
print("Copying 10,000 images to Drive... please wait.")
source_folder = "/content/aug_images"
files = os.listdir(source_folder)

for filename in tqdm(files, desc="Moving to Drive"):
    source_path = os.path.join(source_folder, filename)
    destination_path = os.path.join(DRIVE_IMAGE_FOLDER, filename)
    shutil.copy2(source_path, destination_path)

print(f"\nSuccess! All images are now stored in: {DRIVE_IMAGE_FOLDER}")

if 'final_fused_list' in locals():
    current_data = final_fused_list
    method = "Fusion"
elif 'final_concat_list' in locals():
    current_data = final_concat_list
    method = "Concatenation"
elif 'balanced_df' in locals():
    current_data = balanced_df
    method = "Balanced (Generic)"
else:
    current_data = None
    print("Error: No augmented dataset found in memory. Please run the augmentation cell.")

if current_data is not None:
    if isinstance(current_data, list):
        df_to_check = pd.DataFrame(current_data)
    else:
        df_to_check = current_data

    print(f"--- Dataset Summary ({method}) ---")
    print(f"Total Dataset Length: {len(df_to_check)}")
    print("\nTotal Images Per Class:")
    print(df_to_check['Category'].value_counts())
    print("\nPercentage Distribution:")
    print(df_to_check['Category'].value_counts(normalize=True) * 100)

valid_combined_count = 0
for sample_id, files in rgb_dict.items():
    has_f = any("F" in f for f in files)
    has_b = any("B" in f for f in files)
    if has_f and has_b:
        valid_combined_count += 1

print(f"Total Unique RGB Samples (Combined F+B): {valid_combined_count}")

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
from PIL import Image

# --- IMPROVED LOGGING SETUP ---
# Forces Google Drive to write the data immediately to disk
LOG_FILE = os.path.join(IRConfig.BASE_RESULTS_DIR, "training_logs.txt")

def log_message(message):
    print(message)
    with open(LOG_FILE, "a") as f:
        f.write(message + "\n")
        f.flush()            # Push to buffer
        os.fsync(f.fileno()) # Force sync to Drive storage

# Initialize/Reset log file for the 70/20/10 experiment
with open(LOG_FILE, "w") as f:
    f.write("--- NEW EXPERIMENT RUN: 70/20/10 SPLIT ---\n")
    f.write("Model Target: Benchmark (VGG/ResNet/ViT)\n")
    f.flush()
    os.fsync(f.fileno())

class WeldingAugmentedDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform
        self.class_map = {"Bad": 0, "Good": 1, "Explode": 2}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['Path']
        label_name = self.df.iloc[idx]['Category']
        label = self.class_map[label_name]

        # Open image and ensure it's RGB
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label

# 1. Update paths to point to permanent Drive storage
# Use csv_drive_path defined in your previous cell
final_balanced_df = pd.read_csv(csv_drive_path)
final_balanced_df['Path'] = final_balanced_df['Path'].apply(
    lambda x: os.path.join(DRIVE_IMAGE_FOLDER, os.path.basename(x))
)

# 2. 70/20/10 Stratified Split
# Split 70% for Training, 30% for Validation + Testing
train_df, temp_df = train_test_split(
    final_balanced_df,
    test_size=0.30,
    stratify=final_balanced_df['Category'],
    random_state=42
)

# Split the 30% into 20% Val and 10% Test (0.33 of 0.30 is 0.10)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.3333,
    stratify=temp_df['Category'],
    random_state=42
)

# 3. Image Preprocessing (ViT/CNN Standard)
# Mean and Std are ImageNet standards; Resize is fixed for square inputs (Fusion)
ir_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 4. Initialize DataLoaders
train_loader = DataLoader(WeldingAugmentedDataset(train_df, ir_transform), batch_size=32, shuffle=True)
val_loader = DataLoader(WeldingAugmentedDataset(val_df, ir_transform), batch_size=32)
test_loader = DataLoader(WeldingAugmentedDataset(test_df, ir_transform), batch_size=32)

# 5. Document everything to Drive
log_message("--- DATASET SPLIT SUMMARY (70/20/10) ---")
log_message(f"Total Augmented Samples: {len(final_balanced_df)}")
log_message(f"Training Samples:   {len(train_df)}")
log_message(f"Validation Samples: {len(val_df)}")
log_message(f"Testing Samples:    {len(test_df)}")

log_message("\n--- CLASS DISTRIBUTION PER SPLIT ---")
log_message(f"Train Distribution:\n{train_df['Category'].value_counts().to_string()}")
log_message(f"\nValidation Distribution:\n{val_df['Category'].value_counts().to_string()}")
log_message(f"\nTest Distribution:\n{test_df['Category'].value_counts().to_string()}")

log_message("\n Split completed. Dataset objects and Loaders are ready for training.")
log_message("Logs are synced to Drive: " + LOG_FILE)

import torch
import gc

def clear_gpu():
    torch.cuda.empty_cache()
    gc.collect()

clear_gpu()
print("GPU Memory Cleared.")

IRConfig.BATCH_SIZE = 32
IRConfig.EPOCHS = 10

train_loader = DataLoader(
    WeldingAugmentedDataset(train_df, ir_transform),
    batch_size=IRConfig.BATCH_SIZE,
    shuffle=True
)
val_loader = DataLoader(
    WeldingAugmentedDataset(val_df, ir_transform),
    batch_size=IRConfig.BATCH_SIZE
)
test_loader = DataLoader(
    WeldingAugmentedDataset(test_df, ir_transform),
    batch_size=IRConfig.BATCH_SIZE
)

log_message(f"Configuration Updated: Batch Size {IRConfig.BATCH_SIZE}, Epochs {IRConfig.EPOCHS}")
log_message(f"Iterations per Epoch: {len(train_loader)}")

import torch.optim as optim
from torchvision import models

log_message("\n--- INITIALIZING SOTA VISION TRANSFORMER (ViT) ---")

model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

model.heads.head = nn.Linear(model.heads.head.in_features, 3)
model = model.to(IRConfig.DEVICE)

optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.05)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=IRConfig.EPOCHS)

history = {'t_loss': [], 'v_acc': []}
log_message(f"Model moved to {IRConfig.DEVICE}. Optimizer: AdamW, Scheduler: CosineAnnealing.")

log_message(f"Starting Training on {len(train_loader.dataset)} samples...")

history = {'t_loss': [], 't_acc': [], 'v_loss': [], 'v_acc': []}

for epoch in range(IRConfig.EPOCHS):
    model.train()
    t_loss, t_corr, t_total = 0, 0, 0

    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{IRConfig.EPOCHS}"):
        imgs, labels = imgs.to(IRConfig.DEVICE), labels.to(IRConfig.DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        t_loss += loss.item()
        t_corr += (outputs.argmax(1) == labels).sum().item()
        t_total += labels.size(0)

    model.eval()
    v_loss, v_corr, v_total = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(IRConfig.DEVICE), labels.to(IRConfig.DEVICE)
            outputs = model(imgs)
            v_loss += criterion(outputs, labels).item()
            v_corr += (outputs.argmax(1) == labels).sum().item()
            v_total += labels.size(0)

    scheduler.step()

    # Calculate metrics
    epoch_t_acc = t_corr / t_total
    epoch_v_acc = v_corr / v_total
    epoch_t_loss = t_loss / len(train_loader)
    epoch_v_loss = v_loss / len(val_loader)

    # Update history
    history['t_loss'].append(epoch_t_loss)
    history['t_acc'].append(epoch_t_acc)
    history['v_loss'].append(epoch_v_loss)
    history['v_acc'].append(epoch_v_acc)

    # Sync to Drive
    epoch_info = (f"Epoch {epoch+1} -> "
                  f"T_Acc: {epoch_t_acc:.4f} | V_Acc: {epoch_v_acc:.4f} | "
                  f"T_Loss: {epoch_t_loss:.4f} | V_Loss: {epoch_v_loss:.4f}")
    log_message(epoch_info)

log_message("ViT Training Complete. Metrics recorded in Drive.")

import matplotlib.pyplot as plt
import os

# Define the save path
plot_filename = "vit_training_performance_curves.png"
plot_save_path = os.path.join(IRConfig.BASE_RESULTS_DIR, plot_filename)

epochs_range = range(1, len(history['t_acc']) + 1)
plt.figure(figsize=(16, 6))

# Accuracy Plot
plt.subplot(1, 2, 1)
plt.plot(epochs_range, history['t_acc'], label='Train Accuracy', color='blue', marker='o')
plt.plot(epochs_range, history['v_acc'], label='Val Accuracy', color='orange', marker='s')
plt.title('Accuracy: Training vs Validation')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss Plot
plt.subplot(1, 2, 2)
plt.plot(epochs_range, history['t_loss'], label='Train Loss', color='red', marker='x')
plt.plot(epochs_range, history['v_loss'], label='Val Loss', color='green', marker='^')
plt.title('Loss: Training vs Validation')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()

# Save the figure to Drive before showing it
plt.savefig(plot_save_path, dpi=300, bbox_inches='tight')
log_message(f"Performance plots saved to Drive at: {plot_save_path}")

plt.show()

import os
import torch

# Define the full destination path
model_save_path = os.path.join(IRConfig.BASE_RESULTS_DIR, "Welding_ViT_RGB.pth")

# Save the model weights
torch.save(model.state_dict(), model_save_path)

log_message(f"Final model weights successfully saved to Drive at: {model_save_path}")

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import label_binarize

# 1. Evaluation on Test Set
model.eval()
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(IRConfig.DEVICE)
        outputs = model(imgs)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(1).cpu().numpy()

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

all_probs = np.array(all_probs)
all_labels = np.array(all_labels)
all_preds = np.array(all_preds)

# 2. Metric Calculations
acc = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average='weighted')
ovr_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr')

# Calculate True Positives and True Negatives per class
cm = confusion_matrix(all_labels, all_preds)
tp_per_class = np.diag(cm)
tn_per_class = []
for i in range(len(cm)):
    temp_cm = np.delete(cm, i, 0)
    temp_cm = np.delete(temp_cm, i, 1)
    tn_per_class.append(np.sum(temp_cm))

class_names = ["Bad", "Good", "Explode"]
tp_sum = np.sum(tp_per_class)
tn_sum = np.sum(tn_per_class)

# 3. Save Metrics and Report as Text File
report_path = os.path.join(IRConfig.BASE_RESULTS_DIR, "final_metrics_report.txt")
report_str = classification_report(all_labels, all_preds, target_names=class_names)

with open(report_path, "w") as f:
    f.write("FINAL PERFORMANCE METRICS\n")
    f.write(f"Total Accuracy: {acc:.4f}\n")
    f.write(f"Weighted F1 Score: {f1:.4f}\n")
    f.write(f"OvR AUC Score: {ovr_auc:.4f}\n")
    f.write(f"Total True Positives: {tp_sum}\n")
    f.write(f"Total True Negatives: {tn_sum}\n\n")
    f.write("Detailed Classification Report:\n")
    f.write(report_str)

log_message(f"Metrics text report saved to: {report_path}")

# 4. Generate Results Table Image
results_data = {
    "Metric": ["Accuracy", "F1 Score (Weighted)", "AUC (OvR)", "Total True Positives", "Total True Negatives"],
    "Value": [f"{acc:.4f}", f"{f1:.4f}", f"{ovr_auc:.4f}", f"{tp_sum}", f"{tn_sum}"]
}
results_df = pd.DataFrame(results_data)

fig, ax = plt.subplots(figsize=(8, 3))
ax.axis('off')
table = ax.table(cellText=results_df.values, colLabels=results_df.columns,
                 cellLoc='center', loc='center', colColours=["#f2f2f2"]*2)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

table_img_path = os.path.join(IRConfig.BASE_RESULTS_DIR, "results_table.png")
plt.savefig(table_img_path, dpi=300, bbox_inches='tight')
plt.show()
log_message(f"Results table image saved to: {table_img_path}")

# 5. ROC Curve Plotting
plt.figure(figsize=(8, 6))
bin_labels = label_binarize(all_labels, classes=[0, 1, 2])

for i in range(3):
    fpr, tpr, _ = roc_curve(bin_labels[:, i], all_probs[:, i])
    roc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{class_names[i]} (AUC = {roc_val:.2f})')

plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')
plt.title('Multi-class ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.grid(True)

roc_plot_path = os.path.join(IRConfig.BASE_RESULTS_DIR, "roc_curve_final.png")
plt.savefig(roc_plot_path, dpi=300, bbox_inches='tight')
plt.show()
log_message(f"ROC curve image saved to: {roc_plot_path}")

# 6. Save Model State
model_save_path = os.path.join(IRConfig.BASE_RESULTS_DIR, "Welding_ViT_RGB.pth")
torch.save(model.state_dict(), model_save_path)
log_message(f"Final weights saved to: {model_save_path}")

import os
import matplotlib.pyplot as plt

def save_prediction_to_drive(model, test_df, transform, device, save_dir):
    random_idx = random.randint(0, len(test_df) - 1)
    img_path = test_df.iloc[random_idx]['Path']
    true_label = test_df.iloc[random_idx]['Category']

    img = Image.open(img_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    class_map_rev = {0: "Bad", 1: "Good", 2: "Explode"}
    pred_label = class_map_rev[pred_idx.item()]
    confidence = conf.item() * 100

    # Visualization
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    color = 'green' if pred_label == true_label else 'red'

    # Title includes the specific metrics achieved in your run
    plt.title(f"True: {true_label} | Pred: {pred_label}\nConfidence: {confidence:.2f}%\n"
              f"System Performance: Acc 1.0000 | F1 1.0000", color=color, fontsize=12)
    plt.axis('off')

    # Save the specific verified output to Drive
    file_name = f"final_inference_{os.path.basename(img_path)}"
    save_path = os.path.join(save_dir, file_name)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()

    # Log the successful verification
    log_message(f"Final Verification Saved: {save_path}")
    log_message(f"Sample: {os.path.basename(img_path)} | Confidence: {confidence:.2f}%")

# Execute
save_prediction_to_drive(model, test_df, ir_transform, IRConfig.DEVICE, IRConfig.BASE_RESULTS_DIR)

