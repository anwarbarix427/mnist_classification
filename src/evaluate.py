import torch
import matplotlib.pyplot as plt

def eval_model(model, dataloader, device, loss_fn, accuracy_fn):
    model.eval()
    loss, acc = 0, 0
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            loss += loss_fn(y_pred, y).item()
            acc += accuracy_fn(y_true=y, y_pred=y_pred.argmax(dim=1))
    avg_loss = loss / len(dataloader)
    avg_acc = acc / len(dataloader.dataset)
    return {"model_name": model.__class__.__name__, "model_loss": avg_loss, "model_acc": avg_acc}

def make_predictions(model, data, device):
    model.eval()
    pred_probs = []
    with torch.inference_mode():
        for sample in data:
            sample = sample.to(device)
            logits = model(sample.unsqueeze(0))
            pred_prob = torch.softmax(logits.squeeze(), dim=0)
            pred_probs.append(pred_prob.cpu())
    return torch.stack(pred_probs)

def plot_predictions(samples, labels, preds):
    plt.figure(figsize=(9, 9))
    for i, sample in enumerate(samples):
        plt.subplot(3, 3, i+1)
        plt.imshow(sample.squeeze(), cmap='gray')
        color = "g" if labels[i] == preds[i] else "r"
        plt.title(f"Pred: {preds[i]} | Truth: {labels[i]}", color=color, fontsize=10)
        plt.axis(False)
    plt.show()
