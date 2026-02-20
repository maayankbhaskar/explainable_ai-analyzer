import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelA(nn.Module):
    def __init__(self):
        super(ModelA, self).__init__()

        # First convolution layer
        self.conv1 = nn.Conv2d(
            in_channels=1,   # MNIST images are grayscale
            out_channels=32, # number of filters
            kernel_size=3
        )

        # Second convolution layer
        self.conv2 = nn.Conv2d(32, 64, 3)

        # Fully connected layers
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 digits (0–9)

    def forward(self, x):

        # Convolution → activation → pooling
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)

        # flatten for fully connected layer
        x = x.view(-1, 64 * 5 * 5)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
