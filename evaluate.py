import json
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
from torch.utils.data import Dataset, DataLoader
import av
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTImageProcessor
import numpy as np
from collections import Counter
from model import CustomTimesformer
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, f1_score

# Set base_path to the directory where the dataset is located
base_path = "C:/Users/Saheb/Desktop/Practicum/Practicum Code"  # Update this path

# Focal Loss class (copied from train.py for consistency)
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        else:
            focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Dataset class to load and preprocess SoccerNet-MVFouls videos (aligned with train.py)
class MVFoulsDataset(Dataset):
    def __init__(self, split="train", num_frames=8, image_size=224, base_path=base_path):
        self.split = split
        self.num_frames = num_frames
        self.image_size = image_size
        self.data_dir = os.path.join(base_path, f"{split}_720p")
        with open(os.path.join(self.data_dir, "annotations.json"), 'r') as f:
            data = json.load(f)
            self.labels = data["Actions"]
        self.offense_severity_classes = [
            "No offence",
            "Offence + No card",
            "Offence + Yellow card",
            "Offence + Red card"
        ]
        self.action_type_classes = [
            "Standing tackling",
            "Tackling",
            "High leg",
            "Pushing",
            "Holding",
            "Elbowing",
            "Challenge",
            "Dive"
        ]
        self.processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
        # Filter valid actions based on annotations and video integrity
        self.valid_actions = []
        for action_id in self.labels:
            action = self.labels[action_id]
            offence = action.get("Offence", "")
            severity = action.get("Severity", "")
            action_class = action.get("Action class", "").lower()
            if offence == "No offence":
                offense_severity_label = 0
            elif offence == "Offence":
                if severity == "1.0":
                    offense_severity_label = 1
                elif severity == "3.0":
                    offense_severity_label = 2
                elif severity == "5.0":
                    offense_severity_label = 3
                else:
                    continue
            else:
                continue
            if action_class in [cls.lower() for cls in self.action_type_classes]:
                action_type_label = self.action_type_classes.index(
                    next(cls for cls in self.action_type_classes if cls.lower() == action_class)
                )
            else:
                continue
            video_path = os.path.join(self.data_dir, f"action_{action_id}", "clip_0.mp4")
            try:
                with av.open(video_path) as container:
                    frames = list(container.decode(video=0))  # Force iteration to count frames
                    if not frames or len(frames) < self.num_frames:
                        print(f"Skipping invalid video {video_path}: insufficient frames or decoding failure")
                        continue
            except Exception as e:
                print(f"Skipping invalid video {video_path}: {e}")
                continue
            self.valid_actions.append((action_id, offense_severity_label, action_type_label))
        # Debugging: Print total and filtered actions
        print(f"Total actions in annotations: {len(self.labels)}")
        print(f"Filtered valid actions: {len(self.valid_actions)}")

    def __len__(self):
        return len(self.valid_actions)

    def __getitem__(self, idx):
        action_id, offense_severity_label, action_type_label = self.valid_actions[idx]
        video_path = os.path.join(self.data_dir, f"action_{action_id}", "clip_0.mp4")
        with av.open(video_path) as container:
            frames = list(container.decode(video=0))
            if len(frames) < self.num_frames:
                raise ValueError(f"Video {video_path} has only {len(frames)} frames, less than {self.num_frames}")
            indices = np.linspace(0, len(frames)-1, self.num_frames, dtype=int)
            selected_frames = [frames[int(i)] for i in indices]
            inputs = [self.processor(images=frame.to_image(), return_tensors="pt")['pixel_values'][0] for frame in selected_frames]
            inputs = torch.stack(inputs)  # Shape: (num_frames, 3, 224, 224)
            return inputs, offense_severity_label, action_type_label

# Function to compute evaluation metrics
def compute_metrics(y_true, y_pred, num_classes):
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    w_prec = precision_score(y_true, y_pred, average='weighted', labels=range(num_classes), zero_division=0)
    w_rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    w_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return {
        'balanced_accuracy': bal_acc,
        'weighted_precision': w_prec,
        'weighted_recall': w_rec,
        'weighted_f1': w_f1
    }

# Evaluation function (updated to align with train.py)
def evaluate_model():

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = CustomTimesformer(num_classes_offense=4, num_classes_action=8).to(device)
    
    # Load the saved weights (path aligned with train.py)
    model.load_state_dict(torch.load("C:/Users/Saheb/Desktop/Practicum/Practicum Code/vars_model1.pth" , map_location=device))
    
    # Load train dataset to compute class weights (for FocalLoss consistency)
    train_dataset = MVFoulsDataset(split="train", base_path=base_path)
    
    # Compute class weights for offense_severity
    offense_labels = [label[1] for label in train_dataset.valid_actions]
    offense_counts = Counter(offense_labels)
    total_offense = len(offense_labels)
    num_offense_classes = 4
    offense_weights = [total_offense / (num_offense_classes * offense_counts[c]) if c in offense_counts else 0 for c in range(num_offense_classes)]
    offense_alpha = torch.tensor(offense_weights, dtype=torch.float32).to(device)

    # Compute class weights for action_type
    action_labels = [label[2] for label in train_dataset.valid_actions]
    action_counts = Counter(action_labels)
    total_action = len(action_labels)
    num_action_classes = 8
    action_weights = [total_action / (num_action_classes * action_counts[c]) if c in action_counts else 0 for c in range(num_action_classes)]
    action_alpha = torch.tensor(action_weights, dtype=torch.float32).to(device)

    # Create focal loss instances (aligned with train.py, gamma=3.0)
    criterion_offense = FocalLoss(alpha=offense_alpha, gamma=3.0)
    criterion_action = FocalLoss(alpha=action_alpha, gamma=3.0)
    
    # Load test dataset
    test_dataset = MVFoulsDataset(split="test", base_path=base_path)
    
    if len(test_dataset) == 0:
        print("Warning: No valid samples in test dataset. Skipping testing.")
        return None
    
    test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)  # Aligned batch size with train.py
    
    # Test phase
    model.eval()
    total_test_loss = 0
    y_true_off = []
    y_pred_off = []
    y_true_act = []
    y_pred_act = []
    with torch.no_grad():
        for inputs, labels_offense, labels_action in test_dataloader:
            inputs = inputs.to(device)
            labels_offense = labels_offense.to(device)
            labels_action = labels_action.to(device)
            logits_offense, logits_action = model(inputs)
            
            # Compute loss using FocalLoss (aligned with train.py)
            loss_offense = criterion_offense(logits_offense, labels_offense)
            loss_action = criterion_action(logits_action, labels_action)
            loss = loss_offense + loss_action
            total_test_loss += loss.item()
            
            # Collect predictions for metrics
            pred_off = torch.argmax(logits_offense, dim=1).cpu().numpy()
            pred_act = torch.argmax(logits_action, dim=1).cpu().numpy()
            y_true_off.extend(labels_offense.cpu().numpy())
            y_pred_off.extend(pred_off)
            y_true_act.extend(labels_action.cpu().numpy())
            y_pred_act.extend(pred_act)
    
    avg_test_loss = total_test_loss / len(test_dataloader)
    print(f"Test Loss: {avg_test_loss:.4f}")
    
    # Compute and print metrics
    metrics_off = compute_metrics(y_true_off, y_pred_off, num_classes=4)
    metrics_act = compute_metrics(y_true_act, y_pred_act, num_classes=8)
    
    print("Offense Severity Metrics:")
    print(f"  Balanced Accuracy: {metrics_off['balanced_accuracy']:.4f}")
    print(f"  Weighted Precision: {metrics_off['weighted_precision']:.4f}")
    print(f"  Weighted Recall: {metrics_off['weighted_recall']:.4f}")
    print(f"  Weighted F1 Score: {metrics_off['weighted_f1']:.4f}")
    
    print("Action Type Metrics:")
    print(f"  Balanced Accuracy: {metrics_act['balanced_accuracy']:.4f}")
    print(f"  Weighted Precision: {metrics_act['weighted_precision']:.4f}")
    print(f"  Weighted Recall: {metrics_act['weighted_recall']:.4f}")
    print(f"  Weighted F1 Score: {metrics_act['weighted_f1']:.4f}")
    
    return model

if __name__ == "__main__":
    evaluate_model()
