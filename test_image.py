import torch
from torchvision import datasets, transforms
from modelA import ModelA
from modelB import ModelB

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load trained models
modelA = ModelA().to(device)
modelB = ModelB().to(device)

modelA.load_state_dict(torch.load("modelA.pth", map_location=device))
modelB.load_state_dict(torch.load("modelB.pth", map_location=device))

modelA.eval()
modelB.eval()

# load MNIST test dataset
transform = transforms.ToTensor()

test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# choose one image
image, label = test_data[0]

# add batch dimension (model expects batches)
image = image.unsqueeze(0).to(device)

# predictions
with torch.no_grad():
    outputA = modelA(image)
    outputB = modelB(image)

predA = outputA.argmax(dim=1).item()
predB = outputB.argmax(dim=1).item()

print("Actual Label:", label)
print("Model A Prediction:", predA)
print("Model B Prediction:", predB)

import matplotlib.pyplot as plt

plt.imshow(image.squeeze().cpu(), cmap="gray")
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()

