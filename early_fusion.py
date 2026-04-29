Original file is located at
    https://colab.research.google.com/drive/1NXp8tFk5vbdCRp_t-JUq-1_P5cC3Hbp3
"""

import os
import pandas as pd
import torch
import shutil
import cv2
import numpy as np
import random
from tqdm import tqdm
from PIL import Image as PILImage
from collections import defaultdict

# --- 1. CONFIGURATION ---
class FusionConfig:
    CSV_PATH = "/content/drive/MyDrive/Data_RSW/Data_RSW.csv"
    RGB_DIR = "/content/drive/MyDrive/Images_RGB"
    IR_DIR = "/content/drive/MyDrive/Images_IR"
    BASE_RESULTS_DIR = "/content/drive/MyDrive/Fusion_Results1"
    AUG_FUSED_DIR = "/content/fused_aug_local"
    LOCAL_AUG_DIR = "/content/fused_aug_local" # Keep both for compatibility

    DRIVE_FUSED_IMAGES = "/content/drive/MyDrive/Fusion_Results1/fused_images_10k"

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    LR = 1e-5
    EPOCHS = 10
    LABEL_SMOOTHING = 0.1
    WEIGHT_DECAY = 1e-4

os.makedirs(FusionConfig.AUG_FUSED_DIR, exist_ok=True)
os.makedirs(FusionConfig.BASE_RESULTS_DIR, exist_ok=True)
os.makedirs(FusionConfig.DRIVE_FUSED_IMAGES, exist_ok=True)

def log_fusion(message):
    print(message)
    with open(os.path.join(FusionConfig.BASE_RESULTS_DIR, "fusion_log.txt"), "a") as f:
        f.write(message + "\n")

import os
import pandas as pd
import numpy as np
import re
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

def log_fusion(msg):
    print(msg)
    os.makedirs(FusionConfig.BASE_RESULTS_DIR, exist_ok=True)
    log_p = os.path.join(FusionConfig.BASE_RESULTS_DIR, "fusion_training_log.txt")
    with open(log_p, "a") as f:
        f.write(msg + "\n")

# --- MAPPING FROM CSV ---
df_orig = pd.read_csv(FusionConfig.CSV_PATH).drop_duplicates(subset=["Sample ID"])
label_lookup = df_orig.set_index("Sample ID")["Category"].to_dict()

# --- RGB VIEW FUSION (FRONT + BACK) ---
rgb_groups = defaultdict(list)
for f in os.listdir(FusionConfig.RGB_DIR):
    match = re.search(r'(\d+)', f)
    if match:
        rgb_groups[int(match.group(1))].append(f)

base_pairs = []
temp_rgb_fused = "/content/fused_rgb_temp"
os.makedirs(temp_rgb_fused, exist_ok=True)

log_fusion("Starting RGB Pixel-Averaging and IR Pairing...")

for sid, files in tqdm(rgb_groups.items()):
    if sid not in label_lookup:
        continue

    f_data, b_data = None, None
    for f in files:
        img_path = os.path.join(FusionConfig.RGB_DIR, f)
        img = Image.open(img_path).convert("RGB").resize((224, 224))

        if "F" in f.upper():
            f_data = np.array(img)
        elif "B" in f.upper():
            b_data = np.array(img)

    if f_data is not None and b_data is not None:
        # Pixel-wise averaging
        fused_rgb = np.mean([f_data.astype(np.float32), b_data.astype(np.float32)], axis=0).astype(np.uint8)
        rgb_path = os.path.join(temp_rgb_fused, f"fused_{sid}.jpg")
        Image.fromarray(fused_rgb).save(rgb_path)

        # Pairing with IR
        ir_match = [f for f in os.listdir(FusionConfig.IR_DIR) if f"_{sid}_" in f or f"_{sid}." in f]
        if ir_match:
            base_pairs.append({
                "sid": sid,
                "rgb_path": rgb_path,
                "ir_path": os.path.join(FusionConfig.IR_DIR, ir_match[0]),
                "Category": label_lookup[sid]
            })

log_fusion(f"Mapped {len(base_pairs)} unique fused pairs.")

# --- AUGMENTATION ---
def apply_heavy_jitter(img):
    img = img.astype(np.float32) / 255.0
    val = random.uniform(0.7, 1.3)
    img = np.clip(img * val, 0, 1)
    return (img * 255).astype(np.uint8)

def sync_augment(img, mode, seed):
    random.seed(seed); np.random.seed(seed)
    if mode == "flip": return cv2.flip(img, random.choice([-1, 0, 1]))
    if mode == "rotate":
        M = cv2.getRotationMatrix2D((112, 112), random.randint(-20, 20), 1)
        return cv2.warpAffine(img, M, (224, 224), borderMode=cv2.BORDER_REFLECT)
    if mode == "brightness":
        return cv2.convertScaleAbs(img, alpha=random.uniform(0.8, 1.2), beta=random.randint(-30, 30))
    if mode == "noise":
        n = np.random.normal(0, 15, img.shape).astype(np.int16)
        return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)
    if mode == "blur":
        k = random.choice([3, 5])
        return cv2.GaussianBlur(img, (k, k), 0)
    return img

modes = ["flip", "rotate", "brightness", "noise", "blur", "original"]
target_per_class = 10000 // 3
target_per_mode = target_per_class // len(modes)
final_fused_list = []

log_fusion("Step 2: Generating 10k Synchronized Balanced Dataset...")
for cat in ["Good", "Bad", "Explode"]:
    subset = [x for x in base_pairs if x["Category"] == cat]
    if not subset: continue
    for mode in modes:
        for i in tqdm(range(target_per_mode), desc=f"Augmenting {cat}-{mode}"):
            row = random.choice(subset)
            r_img, i_img = cv2.imread(row["rgb_path"]), cv2.imread(row["ir_path"])
            seed = random.randint(0, 1000000)

            aug_r = apply_heavy_jitter(sync_augment(r_img, mode, seed))
            aug_i = apply_heavy_jitter(sync_augment(i_img, mode, seed))

            fname_r, fname_i = f"F_{cat}_{mode}_{i}_R.jpg", f"F_{cat}_{mode}_{i}_I.jpg"

            # Use FusionConfig.AUG_FUSED_DIR (Local storage)
            rp_local = os.path.join(FusionConfig.AUG_FUSED_DIR, fname_r)
            ip_local = os.path.join(FusionConfig.AUG_FUSED_DIR, fname_i)
            cv2.imwrite(rp_local, aug_r); cv2.imwrite(ip_local, aug_i)

            final_fused_list.append({"rgb": fname_r, "ir": fname_i, "Category": cat, "Label": {"Bad": 0, "Good": 1, "Explode": 2}[cat]})

balanced_df = pd.DataFrame(final_fused_list)
csv_path = os.path.join(FusionConfig.BASE_RESULTS_DIR, "fused_metadata_10k.csv")
balanced_df.to_csv(csv_path, index=False)

# Archive images to Drive
log_fusion(f"Step 3: Archiving images to Drive: {FusionConfig.DRIVE_FUSED_IMAGES}")
for row in tqdm(final_fused_list, desc="Copying to Drive"):
    shutil.copy2(os.path.join(FusionConfig.LOCAL_AUG_DIR, row['rgb']), os.path.join(FusionConfig.DRIVE_FUSED_IMAGES, row['rgb']))
    shutil.copy2(os.path.join(FusionConfig.LOCAL_AUG_DIR, row['ir']), os.path.join(FusionConfig.DRIVE_FUSED_IMAGES, row['ir']))

log_fusion("Archiving Complete. Dataset is secured in Drive.")

from collections import defaultdict
import re
import os

# 1. Group RGB files by Sample ID
rgb_groups = defaultdict(list)
for f in os.listdir(FusionConfig.RGB_DIR):
    if f.lower().endswith(('.jpg', '.png', '.jpeg')):
        match = re.search(r'(\d+)', f)
        if match:
            rgb_groups[int(match.group(1))].append(f)

# 2. Count valid Fused RGB samples (must have both F and B)
valid_fused_rgb_ids = []
for sid, files in rgb_groups.items():
    has_f = any("F" in f.upper() for f in files)
    has_b = any("B" in f.upper() for f in files)
    if has_f and has_b:
        valid_fused_rgb_ids.append(sid)

# 3. Check which of these have a corresponding IR image
ir_ids = set()
for f in os.listdir(FusionConfig.IR_DIR):
    match = re.search(r'(\d+)', f)
    if match:
        ir_ids.add(int(match.group(1)))

final_pair_ids = [sid for sid in valid_fused_rgb_ids if sid in ir_ids]

print("--- Early Fusion Data Audit ---")
print(f"Total IDs with both RGB views (F+B): {len(valid_fused_rgb_ids)}")
print(f"Total unique IR images found:        {len(ir_ids)}")
print("-" * 35)
print(f"FINAL FUSED PAIRS READY (RGB+IR):    {len(final_pair_ids)}")

if len(final_pair_ids) == 495:
    print("\nSuccess: Matches your target of 495 SOTA samples.")
else:
    print(f"\nNote: Found {len(final_pair_ids)} complete pairs out of 495 target.")

import pandas as pd

# 1. Detection Logic for Early Fusion Variables
if 'final_fused_list' in locals():
    current_data = final_fused_list
    method = "Early Fusion (Synchronized Pairs)"
elif 'balanced_df' in locals():
    current_data = balanced_df
    method = "Early Fusion (DataFrame Loaded)"
else:
    current_data = None
    print("Error: No Early Fusion augmented dataset found in memory.")
    print("Please ensure you have executed the 10k Augmentation cell first.")

# 2. Summary Generation
if current_data is not None:
    # Convert list of dicts to DataFrame if necessary
    if isinstance(current_data, list):
        df_to_check = pd.DataFrame(current_data)
    else:
        df_to_check = current_data

    print(f"--- Dataset Summary: {method} ---")
    print(f"Total Synchronized Pairs: {len(df_to_check)}")
    print(f"Total Spectral Images:    {len(df_to_check) * 2} (RGB + IR)")

    print("\nPairs Per Class:")
    print(df_to_check['Category'].value_counts())

    print("\nPercentage Distribution (Goal is ~33.3%):")
    dist = df_to_check['Category'].value_counts(normalize=True) * 100
    for cat, val in dist.items():
        print(f"- {cat:<10}: {val:.2f}%")

    # Final Verification
    if len(df_to_check) >= 9990:
        print("\n SUCCESS: Dataset is fully balanced and SOTA-ready.")
    else:
        print(f"\n WARNING: Dataset size ({len(df_to_check)}) is below the 10k target.")

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
from PIL import Image

LOG_FILE = os.path.join(FusionConfig.BASE_RESULTS_DIR, "early_fusion_training_logs.txt")

def log_fusion_message(message):
    print(message)
    with open(LOG_FILE, "a") as f:
        f.write(message + "\n")
        f.flush()
        os.fsync(f.fileno())

with open(LOG_FILE, "w") as f:
    f.write("--- EARLY FUSION EXPERIMENT RUN: 70/20/10 SPLIT ---\n")
    f.write("Model Target: 6-Channel Vision Transformer (ViT-B/16)\n")
    f.flush()
    os.fsync(f.fileno())

class EarlyFusionDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform
        self.class_map = {"Bad": 0, "Good": 1, "Explode": 2}
        # Path to where images were archived in previous step
        self.img_dir = FusionConfig.DRIVE_FUSED_IMAGES

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Construct absolute paths to the archived images
        rgb_path = os.path.join(self.img_dir, row['rgb'])
        ir_path = os.path.join(self.img_dir, row['ir'])

        # Open both spectral images
        rgb_img = Image.open(rgb_path).convert("RGB")
        ir_img = Image.open(ir_path).convert("RGB")

        if self.transform:
            rgb_tensor = self.transform(rgb_img)
            ir_tensor = self.transform(ir_img)

        # Concatenate along the channel dimension (Dim 0)
        # Resulting shape: [6, 224, 224]
        fused_tensor = torch.cat((rgb_tensor, ir_tensor), dim=0)

        label = self.class_map[row['Category']]
        return fused_tensor, label

# Load from the persistent Drive metadata file
metadata_path = os.path.join(FusionConfig.BASE_RESULTS_DIR, "fused_metadata_10k.csv")
fusion_df = pd.read_csv(metadata_path)

# Stratified Split: 70% Train, 20% Val, 10% Test
train_df, temp_df = train_test_split(
    fusion_df,
    test_size=0.30,
    stratify=fusion_df['Category'],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.3333,
    stratify=temp_df['Category'],
    random_state=42
)

# --- PREPROCESSING & LOADERS ---
fusion_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_loader = DataLoader(EarlyFusionDataset(train_df, fusion_transform), batch_size=FusionConfig.BATCH_SIZE, shuffle=True)
val_loader = DataLoader(EarlyFusionDataset(val_df, fusion_transform), batch_size=FusionConfig.BATCH_SIZE)
test_loader = DataLoader(EarlyFusionDataset(test_df, fusion_transform), batch_size=FusionConfig.BATCH_SIZE)

# --- DOCUMENTATION ---
log_fusion_message("--- EARLY FUSION DATASET SPLIT (70/20/10) ---")
log_fusion_message(f"Total Fused Pairs: {len(fusion_df)}")
log_fusion_message(f"Training Pairs:    {len(train_df)}")
log_fusion_message(f"Validation Pairs:  {len(val_df)}")
log_fusion_message(f"Testing Pairs:     {len(test_df)}")

log_fusion_message("\n--- CLASS DISTRIBUTION (PAIRS) ---")
log_fusion_message(f"Train:\n{train_df['Category'].value_counts().to_string()}")
log_fusion_message(f"\nValidation:\n{val_df['Category'].value_counts().to_string()}")
log_fusion_message(f"\nTest:\n{test_df['Category'].value_counts().to_string()}")

log_fusion_message("\nSplit completed. 6-Channel Tensors are ready for ViT input.")

import torch
import torch.nn as nn
from torchvision import models

class EarlyFusionViT(nn.Module):
    def __init__(self, num_classes=3):
        super(EarlyFusionViT, self).__init__()
        # Load SOTA ViT with ImageNet weights
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

        # Modify Patch Embedding for 6 channels
        old_conv = self.vit.conv_proj
        self.vit.conv_proj = nn.Conv2d(6, 768, kernel_size=(16, 16), stride=(16, 16))

        # Weight Injection: Copy RGB weights to both RGB and IR input slots
        with torch.no_grad():
            self.vit.conv_proj.weight[:, :3, :, :] = old_conv.weight.data
            self.vit.conv_proj.weight[:, 3:, :, :] = old_conv.weight.data
            self.vit.conv_proj.bias.data = old_conv.bias.data

        # Update Head for Good, Bad, Explode
        self.vit.heads.head = nn.Linear(768, num_classes)

    def forward(self, x):
        # Expects x shape: [Batch, 6, 224, 224]
        return self.vit(x)

# Initialize
model = EarlyFusionViT(num_classes=3).to(FusionConfig.DEVICE)
log_fusion_message("Model Initialized: 6-Channel ViT with Pre-trained Weight Injection.")

# Check the internal paths of the first sample in your training set
sample_row = train_df.iloc[0]
print(f"Metadata says RGB image is: {sample_row['rgb']}")
print(f"Metadata says IR image is:  {sample_row['ir']}")

# Check if the file actually exists in the archived Drive folder
full_path_check = os.path.join(FusionConfig.DRIVE_FUSED_IMAGES, sample_row['rgb'])
if os.path.exists(full_path_check):
    print(f" SUCCESS: train_loader is correctly pointing to: {full_path_check}")
else:
    print(f" ERROR: File not found. Check if DRIVE_FUSED_IMAGES path is correct.")

import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from IPython.display import Image as IPythonImage, display

# --- HYPERPARAMETERS ---
TUNED_LR = 1e-6
WEIGHT_DECAY = 0.3
LABEL_SMOOTHING = 0.15
EPOCHS = 10

optimizer = optim.AdamW(model.parameters(), lr=TUNED_LR, weight_decay=WEIGHT_DECAY)
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=TUNED_LR, steps_per_epoch=len(train_loader),
    epochs=EPOCHS, pct_start=0.3
)

# --- TRACKING ---
history = {'t_loss': [], 'v_loss': [], 't_acc': [], 'v_acc': []}
best_acc = 0.0

for epoch in range(EPOCHS):
    # --- TRAIN PHASE ---
    model.train()
    t_loss, t_corr, t_total = 0, 0, 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
        imgs, labels = imgs.to(FusionConfig.DEVICE), labels.to(FusionConfig.DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        t_loss += loss.item()
        t_corr += (outputs.argmax(1) == labels).sum().item()
        t_total += labels.size(0)

    # --- VALIDATION PHASE ---
    model.eval()
    v_loss, v_corr, v_total = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(FusionConfig.DEVICE), labels.to(FusionConfig.DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            v_loss += loss.item()
            v_corr += (outputs.argmax(1) == labels).sum().item()
            v_total += labels.size(0)

    # Save Metrics
    history['t_loss'].append(t_loss/len(train_loader))
    history['v_loss'].append(v_loss/len(val_loader))
    history['t_acc'].append(t_corr/t_total)
    history['v_acc'].append(v_corr/v_total)

    log_line = (f"Epoch {epoch+1}: "
            f"T_Loss: {history['t_loss'][-1]:.4f} | V_Loss: {history['v_loss'][-1]:.4f} | "
            f"T_Acc: {history['t_acc'][-1]:.4f} | V_Acc: {history['v_acc'][-1]:.4f}")

    log_fusion_message(log_line)

    # Save Best Model
    if history['v_acc'][-1] > best_acc:
        best_acc = history['v_acc'][-1]
        torch.save(model.state_dict(), os.path.join(FusionConfig.BASE_RESULTS_DIR, "best_fusion_model.pth"))

plt.figure(figsize=(16, 6))

# Plot 1: Accuracy (Train vs Val)
plt.subplot(1, 2, 1)
plt.plot(history['t_acc'], label='Train Accuracy', color='forestgreen', linewidth=2)
plt.plot(history['v_acc'], label='Val Accuracy', color='darkorange', linewidth=2)
plt.title('Early Fusion: Accuracy Trend')
plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True, alpha=0.3)

# Plot 2: Loss (Train vs Val)
plt.subplot(1, 2, 2)
plt.plot(history['t_loss'], label='Train Loss', color='crimson', linewidth=2)
plt.plot(history['v_loss'], label='Val Loss', color='royalblue', linewidth=2)
plt.title('Early Fusion: Loss Trend')
plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(FusionConfig.BASE_RESULTS_DIR, "fusion_performance.png")
plt.savefig(plot_path)
plt.show()

import os
import torch

# 1. Define the full destination path for the Early Fusion model
# Using 'FusionConfig' to ensure it goes to the correct research folder
model_save_path = os.path.join(FusionConfig.BASE_RESULTS_DIR, "EarlyFusion_ViT_6Channel.pth")

# 2. Save the model weights (state_dict)
# This saves the injected weights and the newly trained 6-channel layer
torch.save(model.state_dict(), model_save_path)

# 3. Log the success message
log_fusion_message(f"Final Early Fusion model weights successfully saved to Drive at: {model_save_path}")

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import label_binarize
import seaborn as sns

# 1. EVALUATION ON TEST SET (6-Channel Input)
model.eval()
all_preds, all_labels, all_probs = [], [], []

log_fusion_message("Initiating Final Evaluation on Early Fusion Test Set...")

with torch.no_grad():
    for imgs, labels in tqdm(test_loader, desc="Testing"):
        # imgs contains the 6-channel stacked (RGB+IR) tensor
        imgs = imgs.to(FusionConfig.DEVICE)
        outputs = model(imgs)

        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(1).cpu().numpy()

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

all_probs = np.array(all_probs)
all_labels = np.array(all_labels)
all_preds = np.array(all_preds)

# 2. METRIC CALCULATIONS
class_names = ["Bad", "Good", "Explode"]
acc = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average='weighted')
ovr_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr')

# Confusion Matrix for TP/TN
cm = confusion_matrix(all_labels, all_preds)
tp_per_class = np.diag(cm)
tn_per_class = []
for i in range(len(cm)):
    temp_cm = np.delete(cm, i, 0)
    temp_cm = np.delete(temp_cm, i, 1)
    tn_per_class.append(np.sum(temp_cm))

tp_sum = np.sum(tp_per_class)
tn_sum = np.sum(tn_per_class)

# 3. SAVE CLASSIFICATION REPORT & METRICS
report_path = os.path.join(FusionConfig.BASE_RESULTS_DIR, "early_fusion_final_report.txt")
report_str = classification_report(all_labels, all_preds, target_names=class_names)

with open(report_path, "w") as f:
    f.write("--- SOTA EARLY FUSION PERFORMANCE REPORT ---\n")
    f.write(f"Model: 6-Channel ViT-B/16\n")
    f.write(f"Total Accuracy: {acc:.4f}\n")
    f.write(f"Weighted F1 Score: {f1:.4f}\n")
    f.write(f"OvR AUC Score: {ovr_auc:.4f}\n")
    f.write(f"Total True Positives: {tp_sum}\n")
    f.write(f"Total True Negatives: {tn_sum}\n\n")
    f.write("Detailed Class-wise Performance:\n")
    f.write(report_str)

print("\n--- Final Classification Report ---")
print(report_str)
log_fusion_message(f"Full metrics report saved at: {report_path}")

# 4. GENERATE SUMMARY TABLE IMAGE
results_df = pd.DataFrame({
    "Metric": ["Accuracy", "F1 Score", "AUC (OvR)", "True Positives", "True Negatives"],
    "Value": [f"{acc:.4f}", f"{f1:.4f}", f"{ovr_auc:.4f}", f"{tp_sum}", f"{tn_sum}"]
})

fig, ax = plt.subplots(figsize=(7, 3))
ax.axis('off')
tbl = ax.table(cellText=results_df.values, colLabels=results_df.columns,
               cellLoc='center', loc='center', colColours=["#e6f2ff"]*2)
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.2, 1.8)
plt.savefig(os.path.join(FusionConfig.BASE_RESULTS_DIR, "fusion_results_table.png"), dpi=300, bbox_inches='tight')
plt.show()

# 5. MULTI-CLASS ROC CURVE
plt.figure(figsize=(9, 7))
bin_labels = label_binarize(all_labels, classes=[0, 1, 2])

for i in range(len(class_names)):
    fpr, tpr, _ = roc_curve(bin_labels[:, i], all_probs[:, i])
    roc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=3, label=f'{class_names[i]} (AUC = {roc_val:.3f})')

plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')
plt.title('Early Fusion ViT: ROC Curves per Category', fontsize=14)
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.legend(loc="lower right"); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(FusionConfig.BASE_RESULTS_DIR, "fusion_roc_curve.png"), dpi=300)
plt.show()

# 6. CONFUSION MATRIX HEATMAP (Bonus for Thesis)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Early Fusion: Confusion Matrix Heatmap')
plt.ylabel('Actual Label'); plt.xlabel('Predicted Label')
plt.savefig(os.path.join(FusionConfig.BASE_RESULTS_DIR, "fusion_confusion_matrix.png"), dpi=300)
plt.show()

import os
import torch
import random
import matplotlib.pyplot as plt
from PIL import Image

def save_fusion_prediction_to_drive(model, test_df, transform, device, save_dir):
    # 1. Select a random sample from the test metadata
    random_idx = random.randint(0, len(test_df) - 1)
    row = test_df.iloc[random_idx]

    # Construct full paths from the archived images directory
    rgb_path = os.path.join(FusionConfig.DRIVE_FUSED_IMAGES, row['rgb'])
    ir_path = os.path.join(FusionConfig.DRIVE_FUSED_IMAGES, row['ir'])
    true_label = row['Category']

    # 2. Process images
    rgb_img = Image.open(rgb_path).convert("RGB")
    ir_img = Image.open(ir_path).convert("RGB")

    # Transform and create 6-channel stack
    rgb_tensor = transform(rgb_img)
    ir_tensor = transform(ir_img)
    input_tensor = torch.cat((rgb_tensor, ir_tensor), dim=0).unsqueeze(0).to(device)

    # 3. Model Inference
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    class_map_rev = {0: "Bad", 1: "Good", 2: "Explode"}
    pred_label = class_map_rev[pred_idx.item()]
    confidence = conf.item() * 100

    # 4. Side-by-Side Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Show Fused RGB
    axes[0].imshow(rgb_img)
    axes[0].set_title("Fused RGB View")
    axes[0].axis('off')

    # Show IR
    axes[1].imshow(ir_img)
    axes[1].set_title("Synchronized IR View")
    axes[1].axis('off')

    # Status Color
    color = 'green' if pred_label == true_label else 'red'

    # Global Title
    plt.suptitle(f"EARLY FUSION VERIFICATION\n"
                 f"True: {true_label} | Pred: {pred_label} ({confidence:.2f}%)\n"
                 f"Model: 6-Channel ViT-B/16 | SOTA Performance",
                 color=color, fontsize=14, fontweight='bold', y=1.05)

    # 5. Save and Log
    file_name = f"fusion_verify_{row['rgb'].split('_R')[0]}.png"
    save_path = os.path.join(save_dir, file_name)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()

    log_fusion_message(f"--- Final Fusion Verification ---")
    log_fusion_message(f"Sample Pair Verified: {row['rgb']} & {row['ir']}")
    log_fusion_message(f"Prediction: {pred_label} | Confidence: {confidence:.2f}% | Path: {save_path}")

# Execute using Early Fusion configurations
save_fusion_prediction_to_drive(
    model,
    test_df,
    fusion_transform,
    FusionConfig.DEVICE,
    FusionConfig.BASE_RESULTS_DIR
)

