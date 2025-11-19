#importing liabraries and dependencies
import json
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
from torch.utils.data import Dataset, DataLoader
import torch.optim.lr_scheduler
import av
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTImageProcessor
from torch.optim import AdamW
import numpy as np
from collections import Counter
from model import CustomTimesformer

# Path to the directory where the dataset is located
base_path = "/teamspace/studios/this_studio/Data" 

# Focal Loss class
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=3.0, reduction='mean', label_smoothing=0.1):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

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

#Class to load and preprocess SoccerNet-MVFouls videos
class MVFoulsDataset(Dataset):
    def __init__(self, split="train", num_frames=16, image_size=224, base_path=base_path):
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
        # Filter valid actions based on annotations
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

# Training function with validation and testing
def train_model():

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
    
    # Clear GPU cache to free up memory
        torch.cuda.empty_cache()
        print("GPU cache cleared")
    
        print(f"GPU memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"GPU memory reserved: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
    else:
        raise ValueError("CUDA is not available. Cannot proceed with GPU training.")

    model = CustomTimesformer(num_classes_offense=4, num_classes_action=8).to(device)
    # Load datasets
    train_dataset = MVFoulsDataset(split="train", base_path=base_path)
    valid_dataset = MVFoulsDataset(split="valid", base_path=base_path)
    test_dataset = MVFoulsDataset(split="test", base_path=base_path)

    if len(train_dataset) == 0:
        raise ValueError("No valid samples in train dataset. Check video files.")
    if len(valid_dataset) == 0:
        print("Warning: No valid samples in valid dataset. Skipping validation.")
        valid_dataloader = None
    else:
        valid_dataloader = DataLoader(valid_dataset, batch_size=4, shuffle=False)
    if len(test_dataset) == 0:
        print("Warning: No valid samples in test dataset. Skipping testing.")
        test_dataloader = None
    else:
        test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)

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

    # Create focal loss instances
    criterion_offense = FocalLoss(alpha=offense_alpha, gamma=3.0)
    criterion_action = FocalLoss(alpha=action_alpha, gamma=3.0)
    

    optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=5e-2)  # Adjusted LR and weight decay
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)  # New LR scheduler
    num_epochs = 60

    # Early stopping parameters
    patience = 5
    best_valid_loss = float('inf')
    counter = 0
    best_model_state = None  # To restore best weights

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        total_train_loss = 0
        batch_count = 0
        for inputs, labels_offense, labels_action in train_dataloader:
            inputs = inputs.to(device)
            labels_offense = labels_offense.to(device)
            labels_action = labels_action.to(device)
            optimizer.zero_grad()
            logits_offense, logits_action = model(inputs)
            loss_offense = criterion_offense(logits_offense, labels_offense)
            loss_action = criterion_action(logits_action, labels_action)
            loss = loss_offense + loss_action
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            batch_count += 1
            if batch_count % 10 == 0:  # Print progress every 10 batches
                print(f"Epoch {epoch+1}, Batch {batch_count}, Loss: {loss.item():.4f}")
        avg_train_loss = total_train_loss / batch_count if batch_count > 0 else 0.0

        # Validation phase
        if valid_dataloader is not None:
            model.eval()
            total_valid_loss = 0
            with torch.no_grad():
                for inputs, labels_offense, labels_action in valid_dataloader:
                    inputs = inputs.to(device)
                    labels_offense = labels_offense.to(device)
                    labels_action = labels_action.to(device)
                    logits_offense, logits_action = model(inputs)
                    loss_offense = criterion_offense(logits_offense, labels_offense)
                    loss_action = criterion_action(logits_action, labels_action)
                    loss = loss_offense + loss_action
                    total_valid_loss += loss.item()
            avg_valid_loss = total_valid_loss / len(valid_dataloader)
        else:
            avg_valid_loss = float('inf')  # Default to infinity if no validation data

        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, Valid Loss: {avg_valid_loss:.4f}")
        
        scheduler.step(avg_valid_loss)
        
        # Early stopping logic
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            best_model_state = model.state_dict()  # Save best weights
            torch.save(best_model_state, "/teamspace/studios/this_studio/model_weights/vars_model.pth")  # Update this path
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Restore best model weights before testing
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Test phase
    if test_dataloader is not None:
        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for inputs, labels_offense, labels_action in test_dataloader:
                inputs = inputs.to(device)
                labels_offense = labels_offense.to(device)
                labels_action = labels_action.to(device)
                logits_offense, logits_action = model(inputs)
                loss_offense = criterion_offense(logits_offense, labels_offense)
                loss_action = criterion_action(logits_action, labels_action)
                loss = loss_offense + loss_action
                total_test_loss += loss.item()
        avg_test_loss = total_test_loss / len(test_dataloader)
    else:
        avg_test_loss = float('inf')  # Default to infinity if no test data
    print(f"Test Loss: {avg_test_loss:.4f}")
    return model

if __name__ == "__main__":
    train_model()
