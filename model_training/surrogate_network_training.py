# Run in coupled_ou_2 environment
# This script processes and visualizes SBI results

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import math
import os


def safe_arctanh(y, eps=0.01):
    # Clamp to avoid extreme values
    y_clamped = max(-1 + eps, min(1 - eps, y))
    return 0.5 * math.log((1 + y_clamped) / (1 - y_clamped))

def safe_inverse_arctanh(x):
    return math.tanh(x)

# Get model name from environment variable or use default
model_name = os.getenv("MODEL_NAME", "exponential_ic_811")
data_file = f'Data/cncr2_band2_{model_name}.json'

print(f"Loading data from: {data_file}", flush=True)

# Load the data from cncr2.json
with open(data_file, 'r') as file:
    data = json.load(file)

input_data = np.array(data['theta'])
output_data = np.array(data['x'])
output_data_cor = [safe_arctanh(i[7]) for i in output_data]

# Take the log of the first 7 values of each i in input_data, keep the 8th value the same
input_data_logged = np.hstack((np.log(input_data[:, :7]), input_data[:, 7:]))
x = torch.tensor(input_data_logged, dtype=torch.float32)

# Convert data to PyTorch tensors
y = torch.tensor(output_data_cor, dtype=torch.float32)

# Define the neural network
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.hidden1 = nn.Linear(8, 32)  # Input dimension changed to 8
        self.hidden2 = nn.Linear(32, 16)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        x = F.relu(self.hidden1(x))
        x = F.relu(self.hidden2(x))
        x = self.output(x)
        return x
# Initialize the network, loss function, and optimizer
net = Net()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)

# Train the network
for epoch in range(50000):
    optimizer.zero_grad()
    outputs = net(x)
    loss = criterion(outputs.squeeze(), y)
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item()}", flush=True)

# Save the trained network
model_path = f"Models/net_full_cncr2_band2_{model_name}.pth"
model_scripted = torch.jit.script(net)  # Export to TorchScript
model_scripted.save(model_path)
print(f"Model saved to {model_path}", flush=True)

# Plot the first 50 actual and predicted y values
actual_y = y
predicted_y = net(x).squeeze().detach().numpy()

plt.figure(figsize=(10, 6))
plt.scatter(range(50), actual_y[:50], label="Actual Y", color="blue", alpha=0.7)
plt.scatter(range(50), predicted_y[:50], label="Predicted Y", color="red", alpha=0.7)
plt.xlabel("Index")
plt.ylabel("Y Value")
plt.title("Point Plot of First 50 Actual and Predicted Y Values")
plt.legend()
plt.show()