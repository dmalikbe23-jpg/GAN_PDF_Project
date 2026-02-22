import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
# =====================================
# 1. LOAD DATASET
# =====================================

data = pd.read_csv("data.csv", encoding="latin1")

# Clean NO2 column
x = data["no2"].replace("NA", np.nan)
x = pd.to_numeric(x, errors='coerce')
x = x.dropna().values
x = x.reshape(-1, 1)

print("Total samples after cleaning:", len(x))

# =====================================
# 2. TRANSFORMATION
# =====================================

r = 102303141

a_r = 0.5 * (r % 7)
b_r = 0.3 * ((r % 5) + 1)

print("a_r =", a_r)
print("b_r =", b_r)

z = x + a_r * np.sin(b_r * x)
z = z.flatten()

# Normalize for stable GAN training
z = (z - np.mean(z)) / np.std(z)

z_tensor = torch.tensor(z, dtype=torch.float32).view(-1, 1)

# =====================================
# 3. DEFINE GAN ARCHITECTURE
# =====================================

latent_dim = 10

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

G = Generator()
D = Discriminator()

criterion = nn.BCELoss()
optimizer_G = optim.Adam(G.parameters(), lr=0.0005)
optimizer_D = optim.Adam(D.parameters(), lr=0.0005)

# =====================================
# 4. TRAINING
# =====================================

epochs = 3000
batch_size = 128

for epoch in range(epochs):

    idx = np.random.randint(0, len(z_tensor), batch_size)
    real_samples = z_tensor[idx]

    real_labels = torch.ones(batch_size, 1)
    fake_labels = torch.zeros(batch_size, 1)

    # ---------------------
    # Train Discriminator
    # ---------------------
    noise = torch.randn(batch_size, latent_dim)
    fake_samples = G(noise)

    D_real = D(real_samples)
    D_fake = D(fake_samples.detach())

    loss_real = criterion(D_real, real_labels)
    loss_fake = criterion(D_fake, fake_labels)

    loss_D = loss_real + loss_fake

    optimizer_D.zero_grad()
    loss_D.backward()
    optimizer_D.step()

    # ---------------------
    # Train Generator
    # ---------------------
    noise = torch.randn(batch_size, latent_dim)
    fake_samples = G(noise)
    D_fake = D(fake_samples)

    loss_G = criterion(D_fake, real_labels)

    optimizer_G.zero_grad()
    loss_G.backward()
    optimizer_G.step()

    if epoch % 300 == 0:
        print(f"Epoch {epoch} | Loss D: {loss_D.item():.4f} | Loss G: {loss_G.item():.4f}")

print("Training Finished")

# =====================================
# 5. GENERATE SAMPLES
# =====================================

with torch.no_grad():
    noise = torch.randn(15000, latent_dim)
    generated_samples = G(noise).numpy().flatten()

# =====================================
# 6. PDF ESTIMATION (KDE)
# =====================================

kde = KernelDensity(kernel='gaussian', bandwidth=0.3)
kde.fit(generated_samples.reshape(-1, 1))

x_grid = np.linspace(min(generated_samples), max(generated_samples), 1000)
log_dens = kde.score_samples(x_grid.reshape(-1, 1))
pdf = np.exp(log_dens)

# =====================================
# 7. PLOT RESULTS
# =====================================

plt.figure(figsize=(8,6))

plt.hist(z, bins=50, density=True, alpha=0.5, label="Real Data (Transformed z)")
plt.plot(x_grid, pdf, linewidth=2, label="GAN Estimated PDF")

plt.title("PDF Estimation using GAN")
plt.xlabel("z")
plt.ylabel("Density")
plt.legend()
plt.show()