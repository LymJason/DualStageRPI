import torch
import torch.nn as nn


class RPIStudentModel(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=128, dropout=0.3):
        super(RPIStudentModel, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat):
        return self.classifier(feat)
