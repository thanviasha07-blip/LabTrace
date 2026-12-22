import time
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.digit_model import DigitCNN


def main():

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    torch.manual_seed(42)

    print("Training device:", device)

    transform = transforms.ToTensor()

    train_data = datasets.MNIST(
        root="dataset/mnist",
        train=True,
        download=False,
        transform=transform
    )

    test_data = datasets.MNIST(
        root="dataset/mnist",
        train=False,
        download=False,
        transform=transform
    )

    train_loader = DataLoader(
        train_data,
        batch_size=128,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_data,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    model = DigitCNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    start = time.time()

    for epoch in range(5):
        print(f"\nEpoch {epoch+1}/5", flush=True)
        model.train()

        running_loss = 0

        for batch, (images, labels) in enumerate(train_loader):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            predictions = model(images)

            loss = criterion(predictions, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (batch + 1) % 100 == 0:
                print(
                    f"Batch {batch+1}/{len(train_loader)}"
                    f" | Loss: {running_loss/100:.4f}",
                    flush=True
                )

                running_loss = 0

    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images).argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    print("\nTRAINING COMPLETE")

    print(
        f"MNIST accuracy: "
        f"{correct/total*100:.2f}%"
    )

    print(
        f"Training and evaluation time: "
        f"{time.time()-start:.1f} seconds"
    )

    Path("models").mkdir(exist_ok=True)

    torch.save(
        model.cpu().state_dict(),
        "models/digit_cnn.pth"
    )

    print("Model saved: models/digit_cnn.pth")


if __name__ == "__main__":
    main()
