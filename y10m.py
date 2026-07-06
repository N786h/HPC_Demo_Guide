import torch
import torch.nn as nn
import torch.optim as optim
import time

print("=" * 55)
print("     PARAM Shakti Deep Learning Demonstration Job")
print("=" * 55)

# 1. Device Diagnostics
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Computing on Device : {device}")

if torch.cuda.is_available():
    print(f"Active GPU Model    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM Allocated      : {torch.cuda.memory_allocated(0)/(1024**2):.2f} MB")
    print(f"Total GPU Count     : {torch.cuda.device_count()}")
else:
    print("Warning: CUDA is not available. Running job on CPU node.")

# 2. Define a Simple CNN (Simulating Cervical Precancer Classification)
class CervicalClassifier(nn.Module):
    def __init__(self):
        super(CervicalClassifier, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 16 x 112 x 112
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 32 x 56 x 56
            nn.Flatten(),
            nn.Linear(32 * 56 * 56, 128),
            nn.ReLU(),
            nn.Linear(128, 3)    # 3 Classes: Normal, Low-grade, High-grade lesions
        )

    def forward(self, x):
        return self.features(x)

# 3. Model Initialization
model = CervicalClassifier().to(device)
print("\n--- Model Architecture ---")
print(model)

# 4. Generate Synthetic Training Data (Representing high-res DIC images of size 224x224)
inputs = torch.randn(64, 3, 224, 224).to(device)
labels = torch.randint(0, 3, (64,)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. Training Loop
print("\n--- Starting Training Loop (10 Epochs) ---")
start_time = time.time()

for epoch in range(1, 11):
    model.train()
    optimizer.zero_grad()
    
    # Forward Pass
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    
    # Backward Pass & Optimize
    loss.backward()
    optimizer.step()
    
    print(f"Epoch [{epoch:02d}/10] | Loss: {loss.item():.6f}")

end_time = time.time()
elapsed = end_time - start_time

print("\n" + "=" * 55)
print("     Job Execution Completed Successfully!")
print(f"     Total Execution Time: {elapsed:.2f} seconds")
print("=" * 55)
