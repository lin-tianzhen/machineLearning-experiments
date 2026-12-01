import torch
import os
import json
import random
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor
from matplotlib import pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "MNIST_data")
TRAIN_LOG_PATH = os.path.join(BASE_DIR, "train_history.json")
TRAIN_CURVE_PATH = os.path.join(BASE_DIR, "train_curve.png")
MODEL_PATH = os.path.join(BASE_DIR, "cnn_mnist.pth")

EPOCHS = 10
BATCH_SIZE = 64
LR = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 4
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_datasets():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_data = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)
    return train_data, test_data

def preview_data(train_data): 
    figure=plt.figure()
    for i in range(9):
        img, label = train_data[i]
        figure.add_subplot(3,3,i+1)
        plt.title(label)
        plt.axis("off")
        plt.imshow(img[0].numpy() * 0.3081 + 0.1307, cmap="gray")
    figure.savefig(os.path.join(BASE_DIR, "mnist_preview.png"))

def build_dataloaders(train_data, test_data):
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader

def show_batch_info(dataloader):
    for X, y in dataloader:
        print(f"Shape of X [N, C, H, W]: {X.shape}")
        print(f"Shape of y: {y.shape} {y.dtype}")
        break

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(7*7*64, 128)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = x.view(x.size(0), -1)  # 展平操作
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x
def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"模型已保存到 {path}")

def load_model(path, device):
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    print(f"已加载模型: {path}")
    return model

def train_epoch(dataloader, model, loss_fn, optimizer, history):
    model.train()  # 开启训练模式
    total_loss = 0
    correct_cnt = 0
    for batch_num, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)  # 数据传入设备
        pred = model(X)                    # 模型预测
        loss = loss_fn(pred, y)            # 计算损失

        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 计算梯度
        optimizer.step()       # 更新参数

        total_loss += loss.item()
        correct_cnt += (pred.argmax(1) == y).sum().item()
        history["batch_loss"].append(loss.item())
        if batch_num % 100 == 0:
            print(f"loss: {loss.item():.6f}  [batch_num:{batch_num}]")
    train_acc = correct_cnt / len(dataloader.dataset) * 100
    return total_loss / len(dataloader), train_acc


def test(dataloader, model, loss_fn):
    model.eval()   # 开启测试模式
    total_samples = len(dataloader.dataset)
    total_loss = 0
    correct_cnt = 0

    with torch.no_grad():  # 测试不计算梯度
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            total_loss += loss_fn(pred, y).item()
            correct_cnt += (pred.argmax(1) == y).sum().item()

    avg_test_loss = total_loss / len(dataloader)
    acc = correct_cnt / total_samples * 100
    print("Test result:")
    print(f" Accuracy: {acc:.2f}%, Avg loss: {avg_test_loss}")
    return acc, avg_test_loss

def plot_history(json_path, png_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    batch_loss = data.get("batch_loss", [])
    epochs = data.get("epochs", [])
    required = ("train_loss", "test_loss", "test_acc")
    if not epochs or not all(all(k in e for k in required) for e in epochs):
        print("训练记录缺少必要字段，跳过绘图")
        return
    epoch_ids = [e["epoch"] for e in epochs]
    train_loss = [e["train_loss"] for e in epochs]
    test_loss = [e["test_loss"] for e in epochs]
    test_acc = [e["test_acc"] for e in epochs]
    train_acc = [e.get("train_acc", float("nan")) for e in epochs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(range(1, len(batch_loss) + 1), batch_loss, color="tab:blue", alpha=0.35, label="batch loss")
    ax1.plot(epoch_ids, train_loss, "o-", color="tab:blue", label="epoch train loss")
    ax1.plot(epoch_ids, test_loss, "s-", color="tab:red", label="epoch test loss")
    ax1.set_xlabel("step / epoch")
    ax1.set_ylabel("loss")
    ax1.set_title("Loss curve")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epoch_ids, train_acc, "o-", color="tab:blue", label="train acc")
    ax2.plot(epoch_ids, test_acc, "o-", color="tab:green", label="test acc")
    ax2.legend()
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy (%)")
    ax2.set_title("Test accuracy")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.show()

def main(force_train=True):
    set_seed()
    print(f"Using {device} device")
    train_data, test_data = build_datasets()
    train_dataloader, test_dataloader = build_dataloaders(train_data, test_data)
    show_batch_info(test_dataloader)

    if os.path.exists(MODEL_PATH) and not force_train:
        model = load_model(MODEL_PATH, device)
        test(test_dataloader, model, nn.CrossEntropyLoss())
        if os.path.exists(TRAIN_LOG_PATH):
            plot_history(TRAIN_LOG_PATH, TRAIN_CURVE_PATH)
        return

    model = SimpleCNN().to(device)
    print(model)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    history = {
        "config": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
                   "weight_decay": WEIGHT_DECAY, "device": device},
        "batch_loss": [],
        "epochs": [],
    }

    best_acc = 0.0
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(EPOCHS):
        print(f"===== Epoch {epoch + 1}/{EPOCHS} =====")
        train_loss, train_acc = train_epoch(train_dataloader, model, loss_fn, optimizer, history)
        test_acc, test_loss = test(test_dataloader, model, loss_fn)
        scheduler.step(test_loss)
        history["epochs"].append({
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
        })

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            bad_epochs = 0
            save_model(model, MODEL_PATH)
        else:
            bad_epochs += 1
            print(f"测试准确率未提升（连续 {bad_epochs} 轮），最佳为第 {best_epoch} 轮 {best_acc:.2f}%")
            if bad_epochs >= PATIENCE:
                print("触发早停，结束训练")
                break

    print(f"最佳模型为第 {best_epoch} 轮，测试准确率 {best_acc:.2f}%")

    with open(TRAIN_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"训练记录已保存到 {TRAIN_LOG_PATH}")

    plot_history(TRAIN_LOG_PATH, TRAIN_CURVE_PATH)

if __name__ == "__main__":
    main()

