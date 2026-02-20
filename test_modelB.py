from modelB import ModelB
import torch

model = ModelB()

x = torch.randn(1, 1, 28, 28)

output = model(x)

print("Output shape:", output.shape)
