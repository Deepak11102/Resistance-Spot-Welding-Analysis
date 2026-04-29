import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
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

if not os.path.exists('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Drive already mounted.")

class IRConfig:
    CSV_PATH = "/content/drive/MyDrive/Data_RSW/Data_RSW.csv"
    IMAGE_DIR = "/content/drive/MyDrive/Images_IR"  # Specific for IR
    AUG_DIR = "/content/drive/MyDrive/Augmented_IR_10k"
    BASE_RESULTS_DIR = "/content/drive/MyDrive/IR_Results"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    LR = 1e-5
    EPOCHS = 10
    LABEL_SMOOTHING = 0.1
    WEIGHT_DECAY = 1e-4

os.makedirs(IRConfig.AUG_DIR, exist_ok=True)
os.makedirs(IRConfig.BASE_RESULTS_DIR, exist_ok=True)

def log_message(message):
    print(message)
    with open(os.path.join(IRConfig.BASE_RESULTS_DIR, "ir_training_log.txt"), "a") as f:
        f.write(message + "\n")

# --- 1. AUGMENTATION UTILITIES ---
def apply_heavy_jitter(img):
    img = img.astype(np.float32) / 255.0
    val = random.uniform(0.7, 1.3)
    img = np.clip(img * val, 0, 1)
    return (img * 255).astype(np.uint8)

def improved_augment(img, mode):
    if mode == "flip": return cv2.flip(img, random.choice([-1, 0, 1]))
    if mode == "rotate":
        M = cv2.getRotationMatrix2D((112, 112), random.randint(-25, 25), 1)
        return cv2.warpAffine(img, M, (224, 224), borderMode=cv2.BORDER_REFLECT)
    if mode == "brightness":
        return cv2.convertScaleAbs(img, alpha=random.uniform(0.8, 1.2), beta=random.randint(-40, 40))
    if mode == "noise":
        n = np.random.normal(0, 20, img.shape).astype(np.int16)
        return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)
    if mode == "blur":
        k = random.choice([3, 5])
        return cv2.GaussianBlur(img, (k, k), 0)
    return img

# --- 2. MAPPING & BALANCING ---
log_message("Starting IR Mapping...")
df_csv = pd.read_csv(IRConfig.CSV_PATH)
df_csv['Sample ID'] = df_csv['Sample ID'].astype(int)
label_lookup = df_csv.groupby('Sample ID')['Category'].first().to_dict()

initial_samples = []
for img_name in os.listdir(IRConfig.IMAGE_DIR):
    match = re.search(r'(\d+)', img_name)
    if match:
        sid = int(match.group(1))
        if sid in label_lookup:
            initial_samples.append({'Path': os.path.join(IRConfig.IMAGE_DIR, img_name), 'Category': label_lookup[sid]})

modes = ["flip", "rotate", "brightness", "noise", "blur", "original"]
target_per_class = 10000 // 3
target_per_mode = target_per_class // len(modes)
final_list = []

for cat in ["Good", "Bad", "Explode"]:
    subset = [x for x in initial_samples if x["Category"] == cat]
    if not subset: continue
    for mode in modes:
        for i in tqdm(range(target_per_mode), desc=f"Augmenting {cat}-{mode}"):
            row = random.choice(subset)
            img = cv2.imread(row["Path"])
            aug_img = apply_heavy_jitter(improved_augment(img, mode))

            p = os.path.join(IRConfig.AUG_DIR, f"IR_{cat}_{mode}_{i}.jpg")
            cv2.imwrite(p, aug_img)
            final_list.append({"Path": p, "Category": cat})

balanced_ir_df = pd.DataFrame(final_list)
class_map = {"Bad": 0, "Good": 1, "Explode": 2}
balanced_ir_df['Label'] = balanced_ir_df['Category'].map(class_map)
balanced_ir_df.to_csv(os.path.join(IRConfig.BASE_RESULTS_DIR, "ir_metadata.csv"), index=False)
log_message(f"IR Dataset Balanced: {balanced_ir_df['Category'].value_counts().to_dict()}")

import shutil
import os
import pandas as pd
from tqdm import tqdm

# 1. Define permanent Drive storage paths for IR
DRIVE_AUG_IR_DIR = "/content/drive/MyDrive/IR_Results/Augmented_IR_10k"
DRIVE_IMAGE_FOLDER_IR = os.path.join(DRIVE_AUG_IR_DIR, "images")
os.makedirs(DRIVE_IMAGE_FOLDER_IR, exist_ok=True)

# 2. Update Paths in DataFrame to point to Drive location
# This ensures that when you load the CSV later, the 'Path' points to Drive, not Colab temporary storage.
drive_balanced_ir_df = balanced_ir_df.copy()
drive_balanced_ir_df['Path'] = drive_balanced_ir_df['Path'].apply(
    lambda x: os.path.join(DRIVE_IMAGE_FOLDER_IR, os.path.basename(x))
)

# 3. Save the Metadata CSV to Drive
csv_drive_path_ir = os.path.join(DRIVE_AUG_IR_DIR, "ir_final_balanced_10000.csv")
drive_balanced_ir_df.to_csv(csv_drive_path_ir, index=False)
print(f"IR Metadata saved to: {csv_drive_path_ir}")

# 4. Copy images from Colab (temporary) to Drive (permanent)
# Note: Since the previous cell already saved images to IRConfig.AUG_DIR,
# we use that as the source to ensure everything is synced.
print("Moving 10,000 IR images to Drive... This may take a few minutes.")

source_folder_ir = IRConfig.AUG_DIR
files_ir = [f for f in os.listdir(source_folder_ir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

for filename in tqdm(files_ir, desc="Archiving IR to Drive"):
    source_path = os.path.join(source_folder_ir, filename)
    destination_path = os.path.join(DRIVE_IMAGE_FOLDER_IR, filename)

    # Check if file already exists to avoid redundant copying
    if not os.path.exists(destination_path):
        shutil.copy2(source_path, destination_path)

print(f"\nSuccess! All IR images and metadata are permanently stored in: {DRIVE_AUG_IR_DIR}")

import pandas as pd

# 1. Identify which IR dataset variable is currently in memory
if 'final_ir_list' in locals():
    current_data_ir = final_ir_list
    method_ir = "Augmented IR (List)"
elif 'balanced_ir_df' in locals():
    current_data_ir = balanced_ir_df
    method_ir = "Augmented IR (DataFrame)"
elif 'drive_balanced_ir_df' in locals():
    current_data_ir = drive_balanced_ir_df
    method_ir = "Augmented IR (Drive-Synced)"
else:
    current_data_ir = None
    print("Error: No augmented IR dataset found. Please run the IR Augmentation/Mapping cell.")

# 2. Process and Display Summary
if current_data_ir is not None:
    # Convert to DataFrame if it's currently a list of dictionaries
    if isinstance(current_data_ir, list):
        df_ir_check = pd.DataFrame(current_data_ir)
    else:
        df_ir_check = current_data_ir

    print(f"{"="*20} IR DATASET SUMMARY {"="*20}")
    print(f"Methodology: {method_ir}")
    print(f"Total IR Images: {len(df_ir_check)}")

    print("\nClass-wise Breakdown:")
    counts = df_ir_check['Category'].value_counts()
    print(counts)

    print("\nPercentage Distribution:")
    percent = df_ir_check['Category'].value_counts(normalize=True) * 100
    print(percent.map("{:.2f}%".format))

    # 3. Path Verification (Checking a random sample)
    sample_path = df_ir_check.iloc[0]['Path']
    print(f"\nSample Image Path: {sample_path}")
    if os.path.exists(sample_path):
        print("Status: Path Verified (Ready for Training)")
    else:
        print("Status: WARNING! Path not found. Check Drive Mount.")
    print("="*55)

import os
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
from PIL import Image

IR_LOG_FILE = os.path.join(IRConfig.BASE_RESULTS_DIR, "ir_training_logs.txt")

def log_ir_message(message):
    print(message)
    with open(IR_LOG_FILE, "a") as f:
        f.write(message + "\n")
        f.flush()
        os.fsync(f.fileno())

with open(IR_LOG_FILE, "w") as f:
    f.write("--- IR EXPERIMENT RUN: 70/20/10 SPLIT ---\n")
    f.write("Domain: Infrared (IR)\n")
    f.write("Model Target: ViT-B/16\n")
    f.flush()
    os.fsync(f.fileno())

class WeldingIRDataset(Dataset):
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

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

final_balanced_ir_df = pd.read_csv(csv_drive_path_ir)

train_ir_df, temp_ir_df = train_test_split(
    final_balanced_ir_df,
    test_size=0.30,
    stratify=final_balanced_ir_df['Category'],
    random_state=42
)

val_ir_df, test_ir_df = train_test_split(
    temp_ir_df,
    test_size=0.3333,
    stratify=temp_ir_df['Category'],
    random_state=42
)

ir_vit_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_loader_ir = DataLoader(WeldingIRDataset(train_ir_df, ir_vit_transform), batch_size=32, shuffle=True)
val_loader_ir = DataLoader(WeldingIRDataset(val_ir_df, ir_vit_transform), batch_size=32)
test_loader_ir = DataLoader(WeldingIRDataset(test_ir_df, ir_vit_transform), batch_size=32)

log_ir_message("--- IR DATASET SPLIT SUMMARY (70/20/10) ---")
log_ir_message(f"Total Augmented IR Samples: {len(final_balanced_ir_df)}")
log_ir_message(f"Training IR Samples:   {len(train_ir_df)}")
log_ir_message(f"Validation IR Samples: {len(val_ir_df)}")
log_ir_message(f"Testing IR Samples:    {len(test_ir_df)}")

log_ir_message("\n--- IR CLASS DISTRIBUTION PER SPLIT ---")
log_ir_message(f"Train IR Distribution:\n{train_ir_df['Category'].value_counts().to_string()}")
log_ir_message(f"\nValidation IR Distribution:\n{val_ir_df['Category'].value_counts().to_string()}")
log_ir_message(f"\nTest IR Distribution:\n{test_ir_df['Category'].value_counts().to_string()}")

log_ir_message("\nIR Split completed. Loaders (train_loader_ir, val_loader_ir, test_loader_ir) are ready.")

import torch.nn as nn
import torch.optim as optim
from torchvision import models

log_ir_message("\n--- INITIALIZING SOTA VISION TRANSFORMER (ViT) FOR IR ---")

# 1. Load Pre-trained ViT-B/16
# We use ImageNet weights as a starting point for feature extraction
model_ir = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

# 2. Modify the Head for 3-class Welding Classification (Bad, Good, Explode)
model_ir.heads.head = nn.Linear(model_ir.heads.head.in_features, 3)

# 3. Move to GPU
model_ir = model_ir.to(IRConfig.DEVICE)

# 4. Optimizer: AdamW with Weight Decay for better generalization
optimizer_ir = optim.AdamW(
    model_ir.parameters(),
    lr=1e-5,
    weight_decay=0.05
)

# 5. Loss Function: CrossEntropy with Label Smoothing to handle noisy IR data
criterion_ir = nn.CrossEntropyLoss(label_smoothing=0.1)

# 6. Scheduler: Cosine Annealing for smooth learning rate decay
scheduler_ir = optim.lr_scheduler.CosineAnnealingLR(
    optimizer_ir,
    T_max=IRConfig.EPOCHS
)

# 7. Metrics Tracking
history_ir = {
    't_loss': [],
    't_acc': [],
    'v_loss': [],
    'v_acc': []
}

log_ir_message(f"IR Model moved to {IRConfig.DEVICE}.")
log_ir_message(f"Optimizer: AdamW (LR=1e-5, WD=0.05)")
log_ir_message(f"Loss Function: CrossEntropy (Smoothing=0.1)")
log_ir_message(f"Scheduler: Cosine Annealing (T_max={IRConfig.EPOCHS})")

import torch

log_ir_message(f"Starting IR Training on {len(train_loader_ir.dataset)} samples...")

# Metric tracking for IR domain
history_ir = {'t_loss': [], 't_acc': [], 'v_loss': [], 'v_acc': []}

for epoch in range(IRConfig.EPOCHS):
    # --- TRAINING PHASE ---
    model_ir.train()
    t_loss, t_corr, t_total = 0, 0, 0

    for imgs, labels in tqdm(train_loader_ir, desc=f"IR Epoch {epoch+1}/{IRConfig.EPOCHS}"):
        imgs, labels = imgs.to(IRConfig.DEVICE), labels.to(IRConfig.DEVICE)

        optimizer_ir.zero_grad()
        outputs = model_ir(imgs)
        loss = criterion_ir(outputs, labels)
        loss.backward()
        optimizer_ir.step()

        t_loss += loss.item()
        t_corr += (outputs.argmax(1) == labels).sum().item()
        t_total += labels.size(0)

    # --- VALIDATION PHASE ---
    model_ir.eval()
    v_loss, v_corr, v_total = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader_ir:
            imgs, labels = imgs.to(IRConfig.DEVICE), labels.to(IRConfig.DEVICE)
            outputs = model_ir(imgs)
            v_loss += criterion_ir(outputs, labels).item()
            v_corr += (outputs.argmax(1) == labels).sum().item()
            v_total += labels.size(0)

    # Step the learning rate scheduler
    scheduler_ir.step()

    # Calculate epoch-wise metrics
    epoch_t_acc = t_corr / t_total
    epoch_v_acc = v_corr / v_total
    epoch_t_loss = t_loss / len(train_loader_ir)
    epoch_v_loss = v_loss / len(val_loader_ir)

    # Update history dictionary
    history_ir['t_loss'].append(epoch_t_loss)
    history_ir['t_acc'].append(epoch_t_acc)
    history_ir['v_loss'].append(epoch_v_loss)
    history_ir['v_acc'].append(epoch_v_acc)

    # Log results to Drive immediately (using the flush/fsync function)
    epoch_info = (f"Epoch {epoch+1} -> "
                  f"T_Acc: {epoch_t_acc:.4f} | V_Acc: {epoch_v_acc:.4f} | "
                  f"T_Loss: {epoch_t_loss:.4f} | V_Loss: {epoch_v_loss:.4f}")
    log_ir_message(epoch_info)

log_ir_message("IR ViT Training Complete. Metrics and Weights recorded in Drive.")

import matplotlib.pyplot as plt
import os

# 1. Define the save path for IR results
ir_plot_filename = "ir_vit_training_performance_curves.png"
ir_plot_save_path = os.path.join(IRConfig.BASE_RESULTS_DIR, ir_plot_filename)

# 2. Setup epoch range based on IR history
ir_epochs_range = range(1, len(history_ir['t_acc']) + 1)
plt.figure(figsize=(16, 6))

# Subplot 1: IR Accuracy Evolution
plt.subplot(1, 2, 1)
plt.plot(ir_epochs_range, history_ir['t_acc'], label='Train Accuracy', color='royalblue', marker='o', linewidth=2)
plt.plot(ir_epochs_range, history_ir['v_acc'], label='Val Accuracy', color='darkorange', marker='s', linewidth=2)
plt.title('IR Accuracy: Training vs Validation', fontsize=14)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.7)

# Subplot 2: IR Loss Evolution
plt.subplot(1, 2, 2)
plt.plot(ir_epochs_range, history_ir['t_loss'], label='Train Loss', color='crimson', marker='x', linewidth=2)
plt.plot(ir_epochs_range, history_ir['v_loss'], label='Val Loss', color='forestgreen', marker='^', linewidth=2)
plt.title('IR Loss: Training vs Validation', fontsize=14)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()

# 3. Save the figure to Drive at 300 DPI for thesis quality
plt.savefig(ir_plot_save_path, dpi=300, bbox_inches='tight')
log_ir_message(f"IR Performance plots saved to Drive at: {ir_plot_save_path}")

plt.show()

import os
import torch

# 1. Define the specific IR destination path
ir_model_save_path = os.path.join(IRConfig.BASE_RESULTS_DIR, "Welding_ViT_IR.pth")

# 2. Save the IR model state dictionary
# Ensure we are saving model_ir (the IR-specific instance)
torch.save(model_ir.state_dict(), ir_model_save_path)

# 3. Final confirmation log synced to Drive
log_ir_message(f"Final IR model weights successfully saved to Drive at: {ir_model_save_path}")

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import label_binarize

# 1. Evaluation on IR Test Set
model_ir.eval()
all_preds_ir, all_labels_ir, all_probs_ir = [], [], []

with torch.no_grad():
    for imgs, labels in test_loader_ir:
        imgs = imgs.to(IRConfig.DEVICE)
        outputs = model_ir(imgs)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(1).cpu().numpy()

        all_probs_ir.extend(probs)
        all_preds_ir.extend(preds)
        all_labels_ir.extend(labels.numpy())

all_probs_ir = np.array(all_probs_ir)
all_labels_ir = np.array(all_labels_ir)
all_preds_ir = np.array(all_preds_ir)

# 2. Metric Calculations for IR Domain
acc_ir = accuracy_score(all_labels_ir, all_preds_ir)
f1_ir = f1_score(all_labels_ir, all_preds_ir, average='weighted')
ovr_auc_ir = roc_auc_score(all_labels_ir, all_probs_ir, multi_class='ovr')

# Confusion Matrix for TP/TN analysis
cm_ir = confusion_matrix(all_labels_ir, all_preds_ir)
tp_per_class_ir = np.diag(cm_ir)
tn_per_class_ir = []
for i in range(len(cm_ir)):
    temp_cm = np.delete(cm_ir, i, 0)
    temp_cm = np.delete(temp_cm, i, 1)
    tn_per_class_ir.append(np.sum(temp_cm))

class_names = ["Bad", "Good", "Explode"]
tp_sum_ir = np.sum(tp_per_class_ir)
tn_sum_ir = np.sum(tn_per_class_ir)

# 3. Save IR Metrics and Report as Text File
report_path_ir = os.path.join(IRConfig.BASE_RESULTS_DIR, "ir_final_metrics_report.txt")
report_str_ir = classification_report(all_labels_ir, all_preds_ir, target_names=class_names)

with open(report_path_ir, "w") as f:
    f.write("FINAL IR PERFORMANCE METRICS\n")
    f.write("="*30 + "\n")
    f.write(f"Total Accuracy: {acc_ir:.4f}\n")
    f.write(f"Weighted F1 Score: {f1_ir:.4f}\n")
    f.write(f"OvR AUC Score: {ovr_auc_ir:.4f}\n")
    f.write(f"Total True Positives: {tp_sum_ir}\n")
    f.write(f"Total True Negatives: {tn_sum_ir}\n\n")
    f.write("Detailed Classification Report:\n")
    f.write(report_str_ir)

log_ir_message(f"IR Metrics text report saved to: {report_path_ir}")

# 4. Generate IR Results Table Image
results_data_ir = {
    "Metric": ["Accuracy", "F1 Score (Weighted)", "AUC (OvR)", "Total True Positives", "Total True Negatives"],
    "Value": [f"{acc_ir:.4f}", f"{f1_ir:.4f}", f"{ovr_auc_ir:.4f}", f"{tp_sum_ir}", f"{tn_sum_ir}"]
}
results_df_ir = pd.DataFrame(results_data_ir)

fig, ax = plt.subplots(figsize=(8, 3))
ax.axis('off')
table = ax.table(cellText=results_df_ir.values, colLabels=results_df_ir.columns,
                 cellLoc='center', loc='center', colColours=["#e6f2ff"]*2)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

table_img_path_ir = os.path.join(IRConfig.BASE_RESULTS_DIR, "ir_results_table.png")
plt.savefig(table_img_path_ir, dpi=300, bbox_inches='tight')
plt.show()
log_ir_message(f"IR Results table image saved to: {table_img_path_ir}")

# 5. IR ROC Curve Plotting
plt.figure(figsize=(8, 6))
bin_labels_ir = label_binarize(all_labels_ir, classes=[0, 1, 2])

for i in range(3):
    fpr, tpr, _ = roc_curve(bin_labels_ir[:, i], all_probs_ir[:, i])
    roc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{class_names[i]} (AUC = {roc_val:.2f})')

plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')
plt.title('Multi-class ROC Curve (Infrared Spectrum)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.grid(True, linestyle=':', alpha=0.6)

roc_plot_path_ir = os.path.join(IRConfig.BASE_RESULTS_DIR, "ir_roc_curve_final.png")
plt.savefig(roc_plot_path_ir, dpi=300, bbox_inches='tight')
plt.show()
log_ir_message(f"IR ROC curve image saved to: {roc_plot_path_ir}")

# 6. Save Final IR Weights
final_model_path_ir = os.path.join(IRConfig.BASE_RESULTS_DIR, "Welding_ViT_IR_Final.pth")
torch.save(model_ir.state_dict(), final_model_path_ir)
log_ir_message(f"Final IR weights successfully saved to: {final_model_path_ir}")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report

# 1. Generate the report dictionary
# all_labels_ir and all_preds_ir are from your previous evaluation cell
report_dict = classification_report(
    all_labels_ir,
    all_preds_ir,
    target_names=["Bad", "Good", "Explode"],
    output_dict=True
)

# 2. Convert to DataFrame for visualization
report_df = pd.DataFrame(report_dict).iloc[:-1, :3].T  # Filter to show only class metrics

# 3. Create Heatmap Visualization
plt.figure(figsize=(10, 6))
sns.heatmap(
    report_df,
    annot=True,
    cmap='Blues',
    fmt='.4f',
    cbar=False,
    annot_kws={"size": 12, "weight": "bold"}
)

plt.title('IR SOTA Classification Report: Precision, Recall, F1-Score', fontsize=15, pad=20)
plt.xlabel('Metrics', fontsize=12)
plt.ylabel('Welding Categories', fontsize=12)

# 4. Save and Log
report_img_path = os.path.join(IRConfig.BASE_RESULTS_DIR, "ir_classification_report_heatmap.png")
plt.savefig(report_img_path, dpi=300, bbox_inches='tight')
plt.show()

log_ir_message(f"IR Classification heatmap saved to: {report_img_path}")

# 5. Print text version for quick verification
print("\n--- IR Spectrum Detailed Classification Report ---")
print(classification_report(all_labels_ir, all_preds_ir, target_names=["Bad", "Good", "Explode"]))

import os
import random
import torch
import matplotlib.pyplot as plt
from PIL import Image

def save_ir_prediction_to_drive(model, test_df, transform, device, save_dir):
    # 1. Randomly select a sample from the IR test set
    random_idx = random.randint(0, len(test_df) - 1)
    img_path = test_df.iloc[random_idx]['Path']
    true_label = test_df.iloc[random_idx]['Category']

    # 2. Process IR image
    img = Image.open(img_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)

    # 3. Perform Inference
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    class_map_rev = {0: "Bad", 1: "Good", 2: "Explode"}
    pred_label = class_map_rev[pred_idx.item()]
    confidence = conf.item() * 100

    # 4. Visualization with SOTA Metrics
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    color = 'green' if pred_label == true_label else 'red'

    # Fetching the final accuracy from history for the title
    final_acc = history_ir['v_acc'][-1]
    final_f1 = f1_ir # Using the f1 score calculated in the evaluation cell

    plt.title(f"IR SPECTRUM INFERENCE\n"
              f"True: {true_label} | Pred: {pred_label}\n"
              f"Confidence: {confidence:.2f}%\n"
              f"SOTA Metrics: Acc {final_acc:.4f} | F1 {final_f1:.4f}",
              color=color, fontsize=12, fontweight='bold')
    plt.axis('off')

    # 5. Save the verified IR output to Drive
    file_name = f"final_ir_inference_{os.path.basename(img_path)}"
    save_path = os.path.join(save_dir, file_name)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()

    # 6. Log to IR training record
    log_ir_message(f"IR Final Verification Saved: {save_path}")
    log_ir_message(f"IR Sample: {os.path.basename(img_path)} | Result: {pred_label} ({confidence:.2f}%)")

# Execute IR Inference
save_ir_prediction_to_drive(
    model_ir,
    test_ir_df,
    ir_vit_transform,
    IRConfig.DEVICE,
    IRConfig.BASE_RESULTS_DIR
)

