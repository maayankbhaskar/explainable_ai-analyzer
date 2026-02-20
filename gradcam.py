from sklearn.metrics.pairwise import cosine_similarity
import random

import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from modelA import ModelA
from modelB import ModelB
from torchvision import datasets, transforms

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODELS ----------------
modelA = ModelA().to(device)
modelA.load_state_dict(torch.load("modelA.pth", map_location=device))
modelA.eval()

modelB = ModelB().to(device)
modelB.load_state_dict(torch.load("modelB.pth", map_location=device))
modelB.eval()

# ---------------- LOAD TEST IMAGE ----------------
transform = transforms.Compose([
    transforms.ToTensor()
])


# =============================
# 🟢 STEP 4: PREPARE INPUT
# =============================


test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# Pick a random image from the test set
random_idx = random.randint(0, len(test_data) - 1)
image, label = test_data[random_idx]


print(f"Randomly selected image index: {random_idx}, label: {label}")


input_image = image.unsqueeze(0).to(device)
input_image.requires_grad_()


# ---------------- GRADCAM CLASS ----------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        # forward hook → save activations
        target_layer.register_forward_hook(self.forward_hook)

        # backward hook → save gradients
        target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output.detach()

    def backward_hook(self, module, grad_input, grad_output):
        # grad_output is a tuple
        self.gradients = grad_output[0].detach()


# ---------------- CREATE GRADCAM OBJECTS ----------------
gradcamA = GradCAM(modelA, modelA.conv1)
gradcamB = GradCAM(modelB, modelB.conv1)

# ---------------- MODEL A HEATMAP ----------------
outputA = modelA(input_image)
pred_class_A = outputA.argmax(dim=1).item()

modelA.zero_grad()
outputA[0, pred_class_A].backward()

print("Grad max:", gradcamA.gradients.abs().max().item())
print("Activation max:", gradcamA.activations.abs().max().item())

gradientsA = gradcamA.gradients.detach().cpu().numpy()[0]
activationsA = gradcamA.activations.detach().cpu().numpy()[0]

weightsA = np.mean(gradientsA, axis=(1, 2))

camA = np.zeros(activationsA.shape[1:], dtype=np.float32)
for i, w in enumerate(weightsA):
    camA += w * activationsA[i]

camA = np.maximum(camA, 0)
camA = cv2.resize(camA, (28, 28))
camA = (camA - camA.min()) / (camA.max() + 1e-8)

print("camA max:", camA.max())
print("camA sum:", camA.sum())


# ---------------- MODEL B HEATMAP ----------------
outputB = modelB(input_image)
pred_class_B = outputB.argmax(dim=1).item()

modelB.zero_grad()
outputB[0, pred_class_B].backward()

gradientsB = gradcamB.gradients.detach().cpu().numpy()[0]
activationsB = gradcamB.activations.detach().cpu().numpy()[0]

weightsB = np.mean(gradientsB, axis=(1, 2))

camB = np.zeros(activationsB.shape[1:], dtype=np.float32)
for i, w in enumerate(weightsB):
    camB += w * activationsB[i]

camB = np.maximum(camB, 0)
camB = cv2.resize(camB, (28, 28))
camB = (camB - camB.min()) / (camB.max() + 1e-8)

# ---------- SIMILARITY SCORE ----------


# normalize heatmaps before comparison
camA_norm = camA / (np.linalg.norm(camA) + 1e-8)
camB_norm = camB / (np.linalg.norm(camB) + 1e-8)

similarity = np.sum(camA_norm * camB_norm)

print(f"\nExplanation Similarity Score: {similarity:.3f}")


# ---------------- OVERLAY HEATMAPS ----------------
original = image.squeeze().numpy()
original = np.uint8(255 * original)
original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

heatmapA = cv2.applyColorMap(np.uint8(255 * camA), cv2.COLORMAP_JET)
overlayA = heatmapA * 0.5 + original

heatmapB = cv2.applyColorMap(np.uint8(255 * camB), cv2.COLORMAP_JET)
overlayB = heatmapB * 0.5 + original

# ---------------- DISPLAY RESULTS ----------------
plt.figure(figsize=(10,4))
plt.suptitle(f"Explanation Similarity: {similarity:.3f}", fontsize=14)


plt.subplot(1,3,1)
plt.imshow(original, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(overlayA)
plt.title(f"Model A → {pred_class_A}")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(overlayB)
plt.title(f"Model B → {pred_class_B}")
plt.axis("off")

plt.show()
