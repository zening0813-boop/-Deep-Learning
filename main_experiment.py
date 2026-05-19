import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ==========================================
# 1. 基础配置与超参数设置
# ==========================================
NUM_CLIENTS = 5          # 客户端总数 (K)
NUM_ROUNDS = 10          # 联邦全局迭代轮数 (Round)
LOCAL_EPOCHS = 2         # 每个客户端本地训练的 Epoch 数
BATCH_SIZE = 64          # 本地训练的 Batch Size
LR = 0.01                # 本地优化器的学习率
DEVICE = torch.device("cpu") # 死死卡住 CPU，确保不爆内存和磁盘

print(f"📡 实验初始化：使用设备 [{DEVICE}]，客户端数: {NUM_CLIENTS}, 总迭代轮数: {NUM_ROUNDS}\n")

# ==========================================
# 2. 构建轻量级多层感知机 (MLP) 模型
# ==========================================
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10) # 10分类任务

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ==========================================
# 3. 模拟学术界标准的 Non-IID 数据切分 (狄利克雷分布)
# ==========================================
def get_mnist_non_iid(num_clients, alpha=0.5):
    """
    使用狄利克雷分布 (Dirichlet Distribution) 模拟非独立同分布数据切分。
    alpha 越小，Non-IID 程度越高 (异质性越强)
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    labels = train_dataset.targets.numpy()
    num_classes = 10
    client_idcs = [[] for _ in range(num_clients)]
    
    for k in range(num_classes):
        label_idcs = np.where(labels == k)[0]
        np.random.shuffle(label_idcs)
        # 用狄利克雷分布生成每个客户端分配到该类别的比例
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        proportions = np.array([p * (len(idx_j) < len(train_dataset) / num_clients) for p, idx_j in zip(proportions, client_idcs)])
        if proportions.sum() == 0:
            proportions = np.ones(num_clients) / num_clients
        proportions = proportions / proportions.sum()
        proportions = (proportions * len(label_idcs)).astype(int)
        
        # 分配索引
        start = 0
        for i in range(num_clients):
            end = start + proportions[i]
            client_idcs[i].extend(label_idcs[start:end])
            start = end

    client_loaders = [DataLoader(Subset(train_dataset, idcs), batch_size=BATCH_SIZE, shuffle=True) for idcs in client_idcs]
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    return client_loaders, test_loader

client_loaders, test_loader = get_mnist_non_iid(NUM_CLIENTS, alpha=0.5)

# ==========================================
# 4. 客户端本地训练逻辑 (Local Update)
# ==========================================
def local_train(model, train_loader, epochs):
    model.train()
    optimizer = optim.SGD(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
    # 返回训练完的本地模型参数快照
    return model.state_dict()

# ==========================================
# 5. 全局测试评估函数 (Global Evaluation)
# ==========================================
def evaluate_global_model(model, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss(reduction='sum')
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100.0 * correct / len(test_loader.dataset)
    return test_loss, accuracy

# ==========================================
# 6. 联邦学习核心主循环 (FedAvg 聚合算法)
# ==========================================
global_model = NeuralNet().to(DEVICE)
history = [] # 用于记录作图的统计数据

print("🚀 开始联邦学习多轮联合迭代训练...")
for r in range(1, NUM_ROUNDS + 1):
    print(f"📊 --- Global Round {r} / {NUM_ROUNDS} ---")
    local_weights = []
    
    # 所有客户端基于当前的全局模型进行本地并行训练
    for client_id in range(NUM_CLIENTS):
        # 深度复制一份全局参数给客户端
        local_model = NeuralNet().to(DEVICE)
        local_model.load_state_dict(global_model.state_dict())
        
        # 本地训练并收集更新后的权重
        weights = local_train(local_model, client_loaders[client_id], LOCAL_EPOCHS)
        local_weights.append(weights)
        print(f" └─ 客户端 [{client_id+1}/{NUM_CLIENTS}] 本地训练完成.")
        
    # 【服务端聚合】：标准的 FedAvg (参数加权平均)
    server_state_dict = global_model.state_dict()
    for key in server_state_dict.keys():
        # 将所有客户端该层的权重累加，然后除以客户端总数
        server_state_dict[key] = torch.stack([local_weights[i][key] for i in range(NUM_CLIENTS)], dim=0).mean(dim=0)
    
    # 将聚合后的最优参数更新回全局中心模型
    global_model.load_state_dict(server_state_dict)
    
    # 评测当前轮次聚合后的全局模型性能
    loss, acc = evaluate_global_model(global_model, test_loader)
    history.append({"Round": r, "Loss": loss, "Accuracy": acc})
    print(f"📢 聚合结果 -> 全局测试集 Loss: {loss:.4f} | 准确率 Accuracy: {acc:.2f}%\n")

# ==========================================
# 7. 导出论文图表和实验数据
# ==========================================
print("📝 正在导出实验图表与论文数据表...")

# 导出为 DataFrame 并保存 CSV，供论文直接调用表格
df_results = pd.DataFrame(history)
df_results.to_csv("experiment_results.csv", index=False)
print(" ✅ 已生成学术规范数据表: 'experiment_results.csv'")

# 自动绘制收敛曲线图 (Convergence Curve)
plt.figure(figsize=(10, 4))

# 准确率曲线
plt.subplot(1, 2, 1)
plt.plot(df_results["Round"], df_results["Accuracy"], marker='o', color='b', label='FedAvg')
plt.xlabel("Global Rounds")
plt.ylabel("Test Accuracy (%)")
plt.title("Model Convergence (Accuracy)")
plt.grid(True)
plt.legend()

# 损失值收敛曲线
plt.subplot(1, 2, 2)
plt.plot(df_results["Round"], df_results["Loss"], marker='s', color='r', label='FedAvg')
plt.xlabel("Global Rounds")
plt.ylabel("Test Loss")
plt.title("Model Convergence (Loss)")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("convergence_curve.png", dpi=300)
print(" ✅ 已生成高清收敛论文插图: 'convergence_curve.png'")
print("\n🎉 整个联邦学习模拟实验已圆满结束！代码已成功落地。")