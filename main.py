import torch
from torch import nn, optim
import random

from src.dataset import get_dataloaders
from src.model import MNISTModelV0
from src.train import train
from src.evaluate import eval_model, make_predictions, plot_predictions
from helper_functions import accuracy_fn

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load data
train_data, test_data, train_loader, test_loader = get_dataloaders(batch_size=32)

# Model
model = MNISTModelV0(28*28, hidden_units=64, output_shape=len(train_data.classes)).to(device)

# Loss & optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# Train
train(model, train_loader, loss_fn, optimizer, device, epochs=5)

# Evaluate
results = eval_model(model, test_loader, device, loss_fn, accuracy_fn)
print("Evaluation Results:", results)

# Predictions
random.seed(42)
samples, labels = zip(*random.sample(list(test_data), k=9))
pred_probs = make_predictions(model, list(samples), device)
pred_classes = pred_probs.argmax(dim=1)

# Plot
plot_predictions(samples, labels, pred_classes)
