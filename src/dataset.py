import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(batch_size=32):
    # Download and transform MNIST dataset
    train_data = datasets.MNIST(
        root="data",
        train=True,
        transform=transforms.ToTensor(),
        download=True
    )
    test_data = datasets.MNIST(
        root="data",
        train=False,
        transform=transforms.ToTensor(),
        download=True
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_data, test_data, train_loader, test_loader
