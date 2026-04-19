# DeepLOB模型实现与评估
# 复现Zhang et al. (2019)的实验

## 1. 导入必要的库和配置环境

import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

import torch
import torch.nn.functional as F
from torch.utils import data
from torchinfo import summary
import torch.nn as nn
import torch.optim as optim

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 检查是否有可用的GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

## 2. 数据预处理函数

def prepare_x(data):
    """
    提取LOB中的前40行特征数据并转置
    这40行表示10个价格水平的买卖价格和数量 (Level 1-10)
    """
    df1 = data[:40, :].T
    return np.array(df1)

def get_label(data):
    """
    提取标签数据 (最后5行，对应未来1,2,3,5,10个事件的价格变化)
    """
    lob = data[-5:, :].T
    return lob

def data_classification(X, Y, T):
    """
    将数据转换为滑动窗口格式用于序列预测
    
    参数:
    X: 特征数据
    Y: 标签数据
    T: 时间窗口长度
    
    返回:
    dataX: 形状为 (N-T+1, T, D) 的特征窗口
    dataY: 形状为 (N-T+1,) 的标签
    """
    [N, D] = X.shape
    df = np.array(X)
    dY = np.array(Y)
    
    dataY = dY[T - 1:N]
    
    dataX = np.zeros((N - T + 1, T, D))
    for i in range(T, N + 1):
        dataX[i - T] = df[i - T:i, :]
    
    return dataX, dataY

## 3. 自定义数据集类

class Dataset(data.Dataset):
    """自定义PyTorch数据集类，用于LOB数据"""
    def __init__(self, data, k, num_classes, T):
        """
        初始化函数
        
        参数:
        data: 原始数据
        k: 预测步长索引 (0-4, 对应未来1,2,3,5,10个事件)
        num_classes: 分类数 (3类: 上涨、不变、下跌)
        T: 时间窗口长度
        """
        self.k = k
        self.num_classes = num_classes
        self.T = T
            
        # 准备特征和标签数据
        x = prepare_x(data)
        y = get_label(data)
        x, y = data_classification(x, y, self.T)
        
        # 提取第k个预测步长的标签，减1转换为0-2的标签
        y = y[:,self.k] - 1
        self.length = len(x)

        # 转换为PyTorch张量
        x = torch.from_numpy(x)
        self.x = torch.unsqueeze(x, 1)  # 添加通道维度
        self.y = torch.from_numpy(y)

    def __len__(self):
        """返回数据集长度"""
        return self.length

    def __getitem__(self, index):
        """获取指定索引的样本"""
        return self.x[index], self.y[index]

## 4. 加载数据

# 加载训练数据
print("加载数据...")
zscore_data = np.loadtxt('Train_Dst_NoAuction_ZScore_CF_7.txt')
zscore_train = zscore_data[:, :int(np.floor(zscore_data.shape[1] * 0.8))]
zscore_val = zscore_data[:, int(np.floor(zscore_data.shape[1] * 0.8)):]

# 加载测试数据 (后3天数据)
zscore_test1 = np.loadtxt('Test_Dst_NoAuction_ZScore_CF_7.txt')
zscore_test2 = np.loadtxt('Test_Dst_NoAuction_ZScore_CF_8.txt')
zscore_test3 = np.loadtxt('Test_Dst_NoAuction_ZScore_CF_9.txt')
zscore_test = np.hstack((zscore_test1, zscore_test2, zscore_test3))

print(f"数据形状 - 训练集: {zscore_train.shape}, 验证集: {zscore_val.shape}, 测试集: {zscore_test.shape}")

## 5. 创建数据加载器

# 设置批量大小
batch_size = 64

# 使用k=4 (对应预测未来10个事件的价格变化)
k_value = 4
print(f"使用预测步长 k={k_value} (对应预测未来10个事件的价格变化)")

# 创建数据集
dataset_train = Dataset(data=zscore_train, k=k_value, num_classes=3, T=100)
dataset_val = Dataset(data=zscore_val, k=k_value, num_classes=3, T=100)
dataset_test = Dataset(data=zscore_test, k=k_value, num_classes=3, T=100)

# 创建数据加载器
train_loader = torch.utils.data.DataLoader(dataset=dataset_train, batch_size=batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(dataset=dataset_val, batch_size=batch_size, shuffle=False)
test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=batch_size, shuffle=False)

print(f"训练集样本形状: {dataset_train.x.shape}, 标签形状: {dataset_train.y.shape}")
print(f"验证集样本数: {len(dataset_val)}, 测试集样本数: {len(dataset_test)}")

# 检查标签分布
train_labels = dataset_train.y.numpy().astype(int)
label_counts = np.bincount(train_labels)
label_percentages = label_counts / len(train_labels) * 100

plt.figure(figsize=(10, 6))
plt.bar(['下跌 (0)', '不变 (1)', '上涨 (2)'], label_counts, color=['#FF9999', '#66B2FF', '#99CC99'])
plt.title('训练集标签分布')
plt.xlabel('价格变动方向')
plt.ylabel('样本数量')

# 在柱状图上添加数值标签和百分比
for i, count in enumerate(label_counts):
    plt.text(i, count + 0.5, f"{count}\n({label_percentages[i]:.1f}%)", 
             ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

## 6. DeepLOB 模型定义

class DeepLOB(nn.Module):
    def __init__(self, y_len):
        """
        DeepLOB模型架构
        
        参数:
        y_len: 输出类别数量
        """
        super().__init__()
        self.y_len = y_len
        
        # 卷积块 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1,2), stride=(1,2)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        
        # 卷积块 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1,2), stride=(1,2)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
        )
        
        # 卷积块 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1,10)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(4,1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )
        
        # Inception模块 1
        self.inp1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        
        # Inception模块 2
        self.inp2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(5,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        
        # Inception模块 3
        self.inp3 = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(64),
        )
        
        # LSTM层
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        
        # 全连接层
        self.fc1 = nn.Linear(64, self.y_len)

    def forward(self, x):
        """
        前向传播函数
        
        参数:
        x: 输入张量, 形状为 [batch_size, 1, T, features]
        
        返回:
        forecast_y: 预测结果概率
        """
        # 初始化LSTM隐藏状态和细胞状态
        h0 = torch.zeros(1, x.size(0), 64).to(device)
        c0 = torch.zeros(1, x.size(0), 64).to(device)
        
        # 卷积块处理
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # Inception模块处理
        x_inp1 = self.inp1(x)
        x_inp2 = self.inp2(x)
        x_inp3 = self.inp3(x)  
        
        # 合并Inception模块的输出
        x = torch.cat((x_inp1, x_inp2, x_inp3), dim=1)
        
        # 重新排列维度以适应LSTM输入
        x = x.permute(0, 2, 1, 3)
        x = torch.reshape(x, (-1, x.shape[1], x.shape[2]))
        
        # LSTM处理
        x, _ = self.lstm(x, (h0, c0))
        
        # 只取LSTM最后一个时间步的输出
        x = x[:, -1, :]
        
        # 全连接层
        x = self.fc1(x)
        
        # Softmax激活
        forecast_y = torch.softmax(x, dim=1)
        
        return forecast_y

## 7. 模型训练函数

def train_model(model, criterion, optimizer, train_loader, val_loader, epochs, model_save_path='./best_val_model_pytorch'):
    """
    模型训练函数
    
    参数:
    model: 神经网络模型
    criterion: 损失函数
    optimizer: 优化器
    train_loader: 训练数据加载器
    val_loader: 验证数据加载器
    epochs: 训练轮数
    model_save_path: 最佳模型保存路径
    
    返回:
    train_losses: 训练损失记录
    val_losses: 验证损失记录
    train_accuracies: 训练准确率记录
    val_accuracies: 验证准确率记录
    """
    train_losses = np.zeros(epochs)
    val_losses = np.zeros(epochs)
    train_accuracies = np.zeros(epochs)
    val_accuracies = np.zeros(epochs)
    
    best_val_loss = np.inf
    best_val_epoch = 0
    
    print("开始训练...")
    for it in tqdm(range(epochs), desc="训练进度"):
        
        # 训练阶段
        model.train()
        t0 = datetime.now()
        train_loss = []
        train_correct = 0
        train_total = 0
        
        for inputs, targets in train_loader:
            # 将数据移至GPU
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)
            
            # 梯度清零
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(inputs)
            
            # 计算损失
            loss = criterion(outputs, targets)
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            # 记录损失
            train_loss.append(loss.item())
            
            # 计算训练准确率
            _, predicted = torch.max(outputs, 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()
        
        # 计算平均训练损失和准确率
        train_loss = np.mean(train_loss)
        train_accuracy = train_correct / train_total
        
        # 验证阶段
        model.eval()
        val_loss = []
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)      
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss.append(loss.item())
                
                # 计算验证准确率
                _, predicted = torch.max(outputs, 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()
        
        # 计算平均验证损失和准确率
        val_loss = np.mean(val_loss)
        val_accuracy = val_correct / val_total
        
        # 记录损失和准确率
        train_losses[it] = train_loss
        val_losses[it] = val_loss
        train_accuracies[it] = train_accuracy
        val_accuracies[it] = val_accuracy
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            torch.save(model, model_save_path)
            best_val_loss = val_loss
            best_val_epoch = it
            print('✓ 模型已保存 - 验证损失: {:.4f}, 验证准确率: {:.4f}'.format(val_loss, val_accuracy))
        
        # 计算训练时间
        dt = datetime.now() - t0
        
        # 输出训练信息
        print(f'轮次 {it+1}/{epochs}, 训练损失: {train_loss:.4f}, 训练准确率: {train_accuracy:.4f}, '
              f'验证损失: {val_loss:.4f}, 验证准确率: {val_accuracy:.4f}, 用时: {dt}, '
              f'最佳验证轮次: {best_val_epoch+1}')
    
    print(f"\n训练完成! 最佳模型在第 {best_val_epoch+1} 轮, 验证损失: {best_val_loss:.4f}")
    return train_losses, val_losses, train_accuracies, val_accuracies

## 8. 模型评估函数

def evaluate_model(model, test_loader, criterion):
    """
    评估模型性能
    
    参数:
    model: 训练好的模型
    test_loader: 测试数据加载器
    criterion: 损失函数
    
    返回:
    test_accuracy: 测试准确率
    all_targets: 真实标签
    all_predictions: 预测标签
    all_probabilities: 预测概率
    test_loss: 测试损失
    """
    model.eval()
    
    all_targets = []
    all_predictions = []
    all_probabilities = []
    test_losses = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            # 将数据移至GPU
            inputs, targets = inputs.to(device, dtype=torch.float), targets.to(device, dtype=torch.int64)
            
            # 前向传播
            outputs = model(inputs)
            
            # 计算损失
            loss = criterion(outputs, targets)
            test_losses.append(loss.item())
            
            # 获取预测
            probabilities, predictions = torch.max(outputs, 1)
            
            # 收集结果
            all_targets.append(targets.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())
            all_probabilities.append(outputs.cpu().numpy())
    
    # 合并结果
    all_targets = np.concatenate(all_targets)
    all_predictions = np.concatenate(all_predictions)
    all_probabilities = np.concatenate(all_probabilities)
    
    # 计算准确率和平均损失
    test_accuracy = accuracy_score(all_targets, all_predictions)
    test_loss = np.mean(test_losses)
    
    print(f"\n测试集评估结果:")
    print(f"测试损失: {test_loss:.4f}")
    print(f"测试准确率: {test_accuracy:.4f}")
    
    return test_accuracy, all_targets, all_predictions, all_probabilities, test_loss

## 9. 可视化函数

def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    """绘制训练和验证的损失和准确率曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))
    
    # 绘制损失曲线
    ax1.plot(train_losses, 'b-', label='训练损失')
    ax1.plot(val_losses, 'r-', label='验证损失')
    ax1.set_title('训练和验证损失', fontsize=15)
    ax1.set_xlabel('轮次', fontsize=12)
    ax1.set_ylabel('损失', fontsize=12)
    ax1.legend(fontsize=12)
    ax1.grid(True)
    
    # 绘制准确率曲线
    ax2.plot(train_accuracies, 'b-', label='训练准确率')
    ax2.plot(val_accuracies, 'r-', label='验证准确率')
    ax2.set_title('训练和验证准确率', fontsize=15)
    ax2.set_xlabel('轮次', fontsize=12)
    ax2.set_ylabel('准确率', fontsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred):
    """绘制混淆矩阵"""
    classes = ['下跌', '不变', '上涨']
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('混淆矩阵', fontsize=15)
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.tight_layout()
    plt.show()
    
    # 计算每个类别的准确率
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    for i, acc in enumerate(class_accuracy):
        print(f"类别 '{classes[i]}' 的准确率: {acc:.4f}")

def plot_classification_report(y_true, y_pred):
    """打印分类报告并可视化关键指标"""
    classes = ['下跌', '不变', '上涨']
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    
    # 打印分类报告
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=classes))
    
    # 可视化类别性能
    metrics = ['precision', 'recall', 'f1-score']
    df_report = pd.DataFrame(report).transpose()
    df_plot = df_report.iloc[0:3][metrics]
    
    plt.figure(figsize=(10, 6))
    df_plot.plot(kind='bar', ax=plt.gca())
    plt.title('各类别的性能指标', fontsize=15)
    plt.xlabel('类别', fontsize=12)
    plt.ylabel('得分', fontsize=12)
    plt.ylim([0, 1])
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_roc_curve(y_true, y_proba):
    """绘制多类别ROC曲线"""
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    
    classes = ['下跌', '不变', '上涨']
    n_classes = len(classes)
    
    # 二值化标签
    y_bin = label_binarize(y_true, classes=range(n_classes))
    
    plt.figure(figsize=(10, 8))
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
        plt.plot(fpr[i], tpr[i], lw=2,
                 label=f'{classes[i]} (AUC = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率 (FPR)', fontsize=12)
    plt.ylabel('真正例率 (TPR)', fontsize=12)
    plt.title('多类别ROC曲线', fontsize=15)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

## 10. 主函数

def main():
    # 初始化模型
    model = DeepLOB(y_len = dataset_train.num_classes)
    model.to(device)
    
    # 打印模型结构
    print("\n模型结构:")
    summary(model, input_size=(batch_size, 1, 100, 40))
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    
    # 训练模型 (如果已经有训练好的模型，可以注释掉这部分)
    train_losses, val_losses, train_accuracies, val_accuracies = train_model(
        model, criterion, optimizer, train_loader, val_loader, epochs=50
    )
    
    # 可视化训练历史
    plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
    
    # 加载最佳模型
    best_model = torch.load('best_val_model_pytorch', weights_only=False)
    
    # 评估模型
    test_accuracy, all_targets, all_predictions, all_probabilities, test_loss = evaluate_model(
        best_model, test_loader, criterion
    )
    
    # 分析评估结果
    plot_confusion_matrix(all_targets, all_predictions)
    plot_classification_report(all_targets, all_predictions)
    plot_roc_curve(all_targets, all_probabilities)

if __name__ == "__main__":
    main()

## 11. 不同预测步长的性能对比实验 (Bonus Task)

def compare_different_horizons():
    """
    分析不同预测步长(k值)下模型的性能，
    测试k=0,1,2,3,4 (对应未来1,2,3,5,10个事件的价格变化)
    """
    # 设置批量大小
    batch_size = 64
    epochs = 30
    
    results = {
        'k': [],
        'horizon': [],
        'test_accuracy': [],
        'precision': [],
        'recall': [],
        'f1_score': []
    }
    
    # 预测步长映射
    horizon_mapping = {0: 1, 1: 2, 2: 3, 3: 5, 4: 10}
    
    for k_value in range(5):
        print(f"\n\n{'='*50}")
        print(f"测试预测步长 k={k_value} (对应未来{horizon_mapping[k_value]}个事件)")
        print(f"{'='*50}")
        
        # 创建数据集
        dataset_train = Dataset(data=zscore_train, k=k_value, num_classes=3, T=100)
        dataset_val = Dataset(data=zscore_val, k=k_value, num_classes=3, T=100)
        dataset_test = Dataset(data=zscore_test, k=k_value, num_classes=3, T=100)
        
        # 创建数据加载器
        train_loader = torch.utils.data.DataLoader(dataset=dataset_train, batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(dataset=dataset_val, batch_size=batch_size, shuffle=False)
        test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=batch_size, shuffle=False)
        
        # 初始化模型
        model = DeepLOB(y_len=dataset_train.num_classes)
        model.to(device)
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        
        # 训练模型
        model_save_path = f'./best_val_model_k{k_value}'
        train_losses, val_losses, train_accuracies, val_accuracies = train_model(
            model, criterion, optimizer, train_loader, val_loader, 
            epochs=epochs, model_save_path=model_save_path
        )
        
        # 加载最佳模型
        best_model = torch.load(model_save_path)
        
        # 评估模型
        test_accuracy, all_targets, all_predictions, all_probabilities, test_loss = evaluate_model(
            best_model, test_loader, criterion
        )
        
        # 获取详细的分类报告
        report = classification_report(all_targets, all_predictions, output_dict=True)
        
        # 记录结果
        results['k'].append(k_value)
        results['horizon'].append(horizon_mapping[k_value])
        results['test_accuracy'].append(test_accuracy)
        results['precision'].append(report['macro avg']['precision'])
        results['recall'].append(report['macro avg']['recall'])
        results['f1_score'].append(report['macro avg']['f1-score'])
    
    # 转换为DataFrame并展示结果
    results_df = pd.DataFrame(results)
    print("\n不同预测步长的性能对比:")
    print(results_df)
    
    # 可视化不同预测步长的性能
    plt.figure(figsize=(12, 8))
    
    metrics = ['test_accuracy', 'precision', 'recall', 'f1_score']
    for metric in metrics:
        plt.plot(results_df['horizon'], results_df[metric], marker='o', label=metric)
    
    plt.title('不同预测步长的模型性能对比', fontsize=15)
    plt.xlabel('预测步长 (未来事件数)', fontsize=12)
    plt.ylabel('性能指标', fontsize=12)
    plt.xticks(results_df['horizon'])
    plt.legend(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    return results_df

## 12. 资产特定与通用模型对比 (Bonus Task)

def compare_asset_specific_vs_universal(assets=['7', '8', '9']):
    """
    比较特定资产模型与通用模型的性能差异
    
    参数:
    assets: 要测试的资产列表
    """
    # 设置批量大小和训练轮数
    batch_size = 64
    epochs = 30
    k_value = 4  # 使用预测未来10个事件的设置
    
    results = {
        'asset': [],
        'model_type': [],
        'test_accuracy': [],
        'precision': [],
        'recall': [],
        'f1_score': []
    }
    
    # 加载通用模型的训练数据
    print("加载通用模型的训练数据...")
    zscore_data = np.loadtxt('Train_Dst_NoAuction_ZScore_CF_7.txt')
    universal_train = zscore_data[:, :int(np.floor(zscore_data.shape[1] * 0.8))]
    universal_val = zscore_data[:, int(np.floor(zscore_data.shape[1] * 0.8)):]
    
    # 创建并训练通用模型
    print("\n训练通用模型...")
    dataset_universal_train = Dataset(data=universal_train, k=k_value, num_classes=3, T=100)
    dataset_universal_val = Dataset(data=universal_val, k=k_value, num_classes=3, T=100)
    
    train_loader = torch.utils.data.DataLoader(dataset=dataset_universal_train, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(dataset=dataset_universal_val, batch_size=batch_size, shuffle=False)
    
    universal_model = DeepLOB(y_len=3)
    universal_model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(universal_model.parameters(), lr=0.0001)
    
    train_losses, val_losses, train_accuracies, val_accuracies = train_model(
        universal_model, criterion, optimizer, train_loader, val_loader, 
        epochs=epochs, model_save_path='./universal_model'
    )
    
    universal_model = torch.load('./universal_model')
    
    # 对每个资产进行测试
    for asset in assets:
        print(f"\n\n{'='*50}")
        print(f"测试资产 {asset}")
        print(f"{'='*50}")
        
        # 加载测试数据
        test_data = np.loadtxt(f'Test_Dst_NoAuction_ZScore_CF_{asset}.txt')
        dataset_test = Dataset(data=test_data, k=k_value, num_classes=3, T=100)
        test_loader = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=batch_size, shuffle=False)
        
        # 使用通用模型评估
        print("\n使用通用模型评估资产", asset)
        test_accuracy, all_targets, all_predictions, all_probabilities, test_loss = evaluate_model(
            universal_model, test_loader, criterion
        )
        
        # 获取详细的分类报告
        report = classification_report(all_targets, all_predictions, output_dict=True)
        
        # 记录通用模型结果
        results['asset'].append(asset)
        results['model_type'].append('通用')
        results['test_accuracy'].append(test_accuracy)
        results['precision'].append(report['macro avg']['precision'])
        results['recall'].append(report['macro avg']['recall'])
        results['f1_score'].append(report['macro avg']['f1-score'])
        
        # 创建并训练资产特定模型
        if asset != '7':  # 如果不是用于训练通用模型的资产
            print(f"\n训练资产 {asset} 的特定模型...")
            asset_data = np.loadtxt(f'Train_Dst_NoAuction_ZScore_CF_{asset}.txt')
            asset_train = asset_data[:, :int(np.floor(asset_data.shape[1] * 0.8))]
            asset_val = asset_data[:, int(np.floor(asset_data.shape[1] * 0.8)):]
            
            dataset_asset_train = Dataset(data=asset_train, k=k_value, num_classes=3, T=100)
            dataset_asset_val = Dataset(data=asset_val, k=k_value, num_classes=3, T=100)
            
            train_loader = torch.utils.data.DataLoader(dataset=dataset_asset_train, batch_size=batch_size, shuffle=True)
            val_loader = torch.utils.data.DataLoader(dataset=dataset_asset_val, batch_size=batch_size, shuffle=False)
            
            asset_model = DeepLOB(y_len=3)
            asset_model.to(device)
            
            optimizer = torch.optim.Adam(asset_model.parameters(), lr=0.0001)
            
            train_losses, val_losses, train_accuracies, val_accuracies = train_model(
                asset_model, criterion, optimizer, train_loader, val_loader, 
                epochs=epochs, model_save_path=f'./asset_model_{asset}'
            )
            
            asset_model = torch.load(f'./asset_model_{asset}')
            
            # 使用资产特定模型评估
            print(f"\n使用特定模型评估资产 {asset}")
            test_accuracy, all_targets, all_predictions, all_probabilities, test_loss = evaluate_model(
                asset_model, test_loader, criterion
            )
            
            # 获取详细的分类报告
            report = classification_report(all_targets, all_predictions, output_dict=True)
            
            # 记录资产特定模型结果
            results['asset'].append(asset)
            results['model_type'].append('特定')
            results['test_accuracy'].append(test_accuracy)
            results['precision'].append(report['macro avg']['precision'])
            results['recall'].append(report['macro avg']['recall'])
            results['f1_score'].append(report['macro avg']['f1-score'])
    
    # 转换为DataFrame并展示结果
    results_df = pd.DataFrame(results)
    print("\n资产特定与通用模型的性能对比:")
    print(results_df)
    
    # 可视化对比结果
    plt.figure(figsize=(14, 10))
    
    # 绘制每个资产的准确率对比
    for i, asset in enumerate(assets):
        asset_data = results_df[results_df['asset'] == asset]
        
        # 获取通用模型和特定模型的结果
        universal_data = asset_data[asset_data['model_type'] == '通用']
        specific_data = asset_data[asset_data['model_type'] == '特定']
        
        x = np.arange(len(['准确率', '精确率', 'F1分数']))
        width = 0.35
        
        plt.subplot(len(assets), 1, i+1)
        plt.bar(x - width/2, 
                [universal_data['test_accuracy'].values[0] if not universal_data.empty else 0,
                 universal_data['precision'].values[0] if not universal_data.empty else 0,
                 universal_data['f1_score'].values[0] if not universal_data.empty else 0], 
                width, label='通用模型')
        
        if not specific_data.empty:
            plt.bar(x + width/2, 
                    [specific_data['test_accuracy'].values[0],
                     specific_data['precision'].values[0],
                     specific_data['f1_score'].values[0]], 
                    width, label='特定模型')
        
        plt.title(f'资产 {asset} - 模型性能对比', fontsize=12)
        plt.ylabel('得分', fontsize=10)
        plt.xticks(x, ['准确率', '精确率', 'F1分数'])
        plt.ylim([0, 1])
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results_df

# 运行奖励任务实验
if __name__ == "__main__":
    print("\n\n{'='*70}")
    print("奖励任务: 分析不同预测步长的模型性能")
    print("{'='*70}")
    horizons_results = compare_different_horizons()
    
    print("\n\n{'='*70}")
    print("奖励任务: 资产特定与通用模型对比")
    print("{'='*70}")
    assets_results = compare_asset_specific_vs_universal()