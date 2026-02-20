import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from modelA import ModelA
from modelB import ModelB

# device (CPU is fine)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# transform: converts images to tensors
transform = transforms.ToTensor()

# download MNIST dataset
train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# create models
modelA = ModelA().to(device)
modelB = ModelB().to(device)

# loss function
criterion = nn.CrossEntropyLoss()

# optimizers
optimizerA = optim.Adam(modelA.parameters(), lr=0.001)
optimizerB = optim.Adam(modelB.parameters(), lr=0.001)

# training function
def train(model, optimizer, name):
    model.train()
    for epoch in range(5):   # train for 5 epochs
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"{name} Epoch {epoch+1}, Loss: {total_loss:.4f}")

# train both models
print("Training Model A...")
train(modelA, optimizerA, "Model A")

print("\nTraining Model B...")
train(modelB, optimizerB, "Model B")

# save trained models
torch.save(modelA.state_dict(), "modelA.pth")
torch.save(modelB.state_dict(), "modelB.pth")

print("\nTraining complete! Models saved.")
