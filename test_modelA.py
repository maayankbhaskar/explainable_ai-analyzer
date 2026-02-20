from modelA import ModelA
import torch

# create model
model = ModelA()

# create dummy image
x = torch.randn(1, 1, 28, 28)

# pass image through model
output = model(x)

print("Output shape:", output.shape)
