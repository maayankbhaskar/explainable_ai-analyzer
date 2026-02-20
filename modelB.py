import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelB(nn.Module):
    def __init__(self):
        super(ModelB, self).__init__()

        # Convolution block 1
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 32, 3)

        # Convolution block 2
        self.conv3 = nn.Conv2d(32, 64, 3)
        self.conv4 = nn.Conv2d(64, 64, 3)

        # Dropout for better generalization
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # Fully connected layers
        self.fc1 = nn.Linear(64 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):

        # Block 1
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)

        # Block 2
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.max_pool2d(x, 2)

        x = self.dropout1(x)

        # Flatten
        x = x.view(-1, 64 * 4 * 4)

        x = F.relu(self.fc1(x))
        x = self.dropout2(x)

        x = self.fc2(x)

        return x
