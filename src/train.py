import torch
from tqdm.auto import tqdm

def train(model, train_loader, loss_fn, optimizer, device, epochs=5):
    model.to(device)
    history = {"train_loss": []}

    for epoch in tqdm(range(epochs)):
        model.train()
        train_loss = 0

        for batch, (X, y) in enumerate(train_loader):
            X, y = X.to(device), y.to(device)

            # Forward
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            train_loss += loss.item()

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        avg_loss = train_loss / len(train_loader)
        history["train_loss"].append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs} - avg loss: {avg_loss:.5f}")

    return history
