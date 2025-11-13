import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.optim import AdamW
import matplotlib.pyplot as plt

from vision_transformer import VisionTransformer
from vit_configs import ViTConfig

cfg = ViTConfig()
epochs = 300
batch_size = 128
lr = 1e-3
device = 'cuda:0'
torch.manual_seed(0)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2023, 0.1994, 0.2010),
    ),
])

training_set = datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform)
testing_set = datasets.CIFAR10(root="./data", train=False,
                               download=True, transform=transform)

train_loader = DataLoader(training_set, batch_size=batch_size, shuffle=True,
                          num_workers=4, pin_memory=True
                          )
test_loader = DataLoader(testing_set, batch_size=batch_size, shuffle=False,
                         num_workers=4, pin_memory=True
                         )


model = VisionTransformer(image_size=cfg.image_size,
                          patch_size=cfg.patch_size,
                          d_model=cfg.d_model,
                          d_ff=cfg.d_model,
                          n_layers=cfg.n_layers,
                          n_heads=cfg.n_heads,
                          n_classes=10)
model.to(device)

optimizer = AdamW(params=model.parameters(), lr=lr)

criterion = nn.CrossEntropyLoss()

train_accs = []
test_accs = []

for epoch in range(1, epochs + 1):
    # Train
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / total
    train_acc = correct / total * 100.0
    train_accs.append(train_acc)

    # Eval
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    test_acc = correct / total * 100.0
    test_accs.append(test_acc)

    print(
        f"Epoch {epoch:02d}: "
        f"train_loss={train_loss:.4f} "
        f"train_acc={train_acc:.2f}% "
        f"test_acc={test_acc:.2f}%"
    )

plt.close('all')
fig, ax = plt.subplots(1, 1, constrained_layout=True, figsize=(5,3))
ax.plot(train_accs, label="train")
ax.set_xlabel("Epochs", fontsize=16)
ax.set_ylabel("Accuracy (train)", fontsize=16)
ax.set_title("Sanity check: overfitting a ViT on CIFAR10", fontsize=14)
ax.grid(which="both", alpha=0.9)
plt.savefig("./sanity_check.pdf")
