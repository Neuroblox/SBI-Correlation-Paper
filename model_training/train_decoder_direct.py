# Fisher-z robustness check (Reviewer 3): the same decoder as surrogate_network_training.py
# (8 -> 32 -> 16 -> 1, Adam lr 0.01, 50,000 full-batch epochs) but regressing the noiseless
# correlation directly instead of its clipped Fisher z-transform.
#
# Usage (from project root):  MODEL_NAME=scaling_730 python model_training/train_decoder_direct.py
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

model_name = os.getenv("MODEL_NAME", "scaling_730")
with open(f"Data/cncr2_band2_{model_name}.json") as file:
    data = json.load(file)
theta = np.array(data["theta"])
x = torch.tensor(np.hstack((np.log(theta[:, :7]), theta[:, 7:])), dtype=torch.float32)
y = torch.tensor(np.array(data["x"])[:, 7], dtype=torch.float32)       # untransformed correlation


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(8, 32)
        self.hidden2 = nn.Linear(32, 16)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        x = F.relu(self.hidden1(x))
        x = F.relu(self.hidden2(x))
        return self.output(x)


net = Net()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
for epoch in range(50000):
    optimizer.zero_grad()
    loss = criterion(net(x).squeeze(), y)
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item()}", flush=True)

path = f"Models/net_direct_cncr2_band2_{model_name}.pth"
torch.jit.script(net).save(path)
print(f"Model saved to {path}", flush=True)
