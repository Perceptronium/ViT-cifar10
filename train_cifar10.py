import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.optim import AdamW

from vision_transformer import VisionTransformer
from vit_configs import ViTConfig

cfg = ViTConfig()
epochs = 100
batch_size = 32
lr = 1e-3
device = 'cpu'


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

    print(
        f"Epoch {epoch:02d}: "
        f"train_loss={train_loss:.4f} "
        f"train_acc={train_acc:.2f}% "
        f"test_acc={test_acc:.2f}%"
    )
