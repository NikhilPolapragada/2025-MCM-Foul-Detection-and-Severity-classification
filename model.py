import torch
import torch.nn as nn
from transformers import TimesformerModel

class CustomTimesformer(nn.Module):
    def __init__(self, num_classes_offense=4, num_classes_action=8):
        super().__init__()
        self.timesformer = TimesformerModel.from_pretrained("facebook/timesformer-base-finetuned-k600")
        self.classifier_offense = nn.Linear(self.timesformer.config.hidden_size, num_classes_offense)
        self.classifier_action = nn.Linear(self.timesformer.config.hidden_size, num_classes_action)

    def forward(self, pixel_values):
        outputs = self.timesformer(pixel_values)
        # Use global average pooling over the temporal dimension since pooler_output is not available
        pooled_output = torch.mean(outputs.last_hidden_state, dim=1)  # Shape: (batch_size, hidden_size)
        logits_offense = self.classifier_offense(pooled_output)
        logits_action = self.classifier_action(pooled_output)
        return logits_offense, logits_action
