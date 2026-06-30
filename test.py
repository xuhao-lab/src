import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report
import matplotlib.pyplot as plt
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
from model import FeatureGCNTransformer


#专用测试集Dataset类
class HerbTestDataset(Dataset):
    """
    读取独立测试集（目录结构：测试集根目录/标签文件夹/图片文件）
    无train/val/test拆分，读取所有有效图片
    """

    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform

        # 1. 读取所有类别（标签文件夹名）
        self.classes = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
        self.classes.sort()  # 固定类别顺序
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        # 2. 读取所有有效图片（支持jpg/jpeg/png/bmp）
        self.samples = []
        self._load_all_samples()

        # 3. 打印加载信息
        print(f"[测试集] 加载完成：")
        print(f"类别数：{len(self.classes)} ({', '.join(self.classes)})")
        print(f"总有效图片数：{len(self.samples)}")
        # 按类别统计数量
        cls_count = {cls: 0 for cls in self.classes}
        for path, idx in self.samples:
            cls_name = self.classes[idx]
            cls_count[cls_name] += 1
        for cls_name, count in cls_count.items():
            print(f"    - {cls_name}：{count} 张")

    def _load_all_samples(self):
        """加载所有有效图片，过滤损坏/非图片文件"""
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        for cls_name in self.classes:
            cls_dir = os.path.join(self.root, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            # 遍历当前类别下的所有文件
            for fname in os.listdir(cls_dir):
                # 过滤隐藏文件/非图片文件
                if fname.startswith('.') or not fname.lower().endswith(valid_extensions):
                    continue
                img_path = os.path.join(cls_dir, fname)
                # 校验图片是否可正常读取（过滤损坏文件）
                try:
                    with Image.open(img_path) as img:
                        img.verify()  # 验证图片完整性
                    self.samples.append((img_path, self.class_to_idx[cls_name]))
                except Exception as e:
                    print(f"⚠跳过损坏图片：{img_path} (错误：{str(e)[:50]})")

    def __getitem__(self, index):
        """读取单张图片+标签"""
        img_path, label = self.samples[index]
        # 读取图片（确保RGB格式）
        with Image.open(img_path) as img:
            img = img.convert('RGB')
        # 应用预处理
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def __len__(self):
        """返回总图片数"""
        return len(self.samples)


#  复用原有工具函数
def calculate_per_class_metrics(all_labels, all_preds, class_names):
    num_classes = len(class_names)
    idx_to_class = {i: name for i, name in enumerate(class_names)}

    # 每类准确率
    class_correct = np.zeros(num_classes)
    class_total = np.zeros(num_classes)
    for label, pred in zip(all_labels, all_preds):
        class_total[label] += 1
        if label == pred:
            class_correct[label] += 1
    acc_per_class = class_correct / np.maximum(class_total, 1)

    # 每类Precision/Recall/F1
    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)

    # 整理每类指标
    per_class_metrics = {}
    for idx in range(num_classes):
        cls_name = idx_to_class[idx]
        per_class_metrics[cls_name] = {
            "类别索引": idx,
            "类别名称": cls_name,
            "准确率(Accuracy)": round(acc_per_class[idx], 4),
            "精确率(Precision)": round(precision_per_class[idx], 4),
            "召回率(Recall)": round(recall_per_class[idx], 4),
            "F1分数(F1-Score)": round(f1_per_class[idx], 4),
            "总样本数": int(class_total[idx]),
            "正确预测数": int(class_correct[idx]),
            "错误预测数": int(class_total[idx] - class_correct[idx])
        }

    # 总体指标
    overall_metrics = {
        "总体准确率(Overall Accuracy)": round(accuracy_score(all_labels, all_preds), 4),
        "宏平均精确率(Macro Precision)": round(precision_score(all_labels, all_preds, average="macro", zero_division=0),
                                               4),
        "宏平均召回率(Macro Recall)": round(recall_score(all_labels, all_preds, average="macro", zero_division=0), 4),
        "宏平均F1(Macro F1)": round(f1_score(all_labels, all_preds, average="macro", zero_division=0), 4),
        "微平均精确率(Micro Precision)": round(precision_score(all_labels, all_preds, average="micro", zero_division=0),
                                               4),
        "微平均召回率(Micro Recall)": round(recall_score(all_labels, all_preds, average="micro", zero_division=0), 4),
        "微平均F1(Micro F1)": round(f1_score(all_labels, all_preds, average="micro", zero_division=0), 4),
        "加权平均精确率(Weighted Precision)": round(
            precision_score(all_labels, all_preds, average="weighted", zero_division=0), 4),
        "加权平均召回率(Weighted Recall)": round(
            recall_score(all_labels, all_preds, average="weighted", zero_division=0), 4),
        "加权平均F1(Weighted F1)": round(f1_score(all_labels, all_preds, average="weighted", zero_division=0), 4),
        "测试集总样本数": len(all_labels)
    }

    return per_class_metrics, overall_metrics


def plot_confusion_matrix(y_true, y_pred, class_names, save_path="./confusion_matrix.png"):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig_size = min(20, len(class_names) * 1.2)
    plt.figure(figsize=(fig_size, fig_size))

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    im = plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("混淆矩阵（测试集）", fontsize=14)
    plt.colorbar(im, shrink=0.8)

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha='right', fontsize=8)
    plt.yticks(tick_marks, class_names, fontsize=8)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})"
            plt.text(j, i, text,
                     horizontalalignment="center",
                     verticalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=6)

    plt.tight_layout()
    plt.ylabel("真实标签", fontsize=12)
    plt.xlabel("预测标签", fontsize=12)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f" 混淆矩阵已保存至: {save_path}")


# 核心测试函数
def test_model(model_path, data_root, input_size=224, batch_size=8, num_classes=50):
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 数据预处理
    test_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. 加载测试集（使用专用TestDataset，无拆分）
    test_dataset = HerbTestDataset(data_root, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if os.name == "nt" else 4,  # Windows下num_workers=0避免报错
        pin_memory=True if device.type == "cuda" else False
    )
    class_names = test_dataset.classes

    # 3. 加载模型（与训练参数一致）
    model = FeatureGCNTransformer(
        num_classes=num_classes,
        hidden_dim=256,
        window_size=4,
        num_heads=2,
        dropout_rate=0.1
    ).to(device)

    # 加载权重（兼容checkpoint和纯state_dict）
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"加载模型 checkpoint (epoch {checkpoint.get('epoch', 'unknown')})")
    else:
        model.load_state_dict(checkpoint)
        print(f"加载模型 state_dict")
    model.eval()

    # 4. 推理
    all_preds = []
    all_labels = []
    all_probs = []

    print("\n开始推理...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            preds = model(images)
            probs = torch.softmax(preds, dim=-1)

            all_preds.extend(torch.argmax(preds, dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            # 打印进度
            if (batch_idx + 1) % 5 == 0:
                processed = (batch_idx + 1) * batch_size
                total = len(test_dataset)
                print(f"进度: {processed}/{total} 张 ({processed / total * 100:.1f}%)")

    # 5. 计算指标
    per_class_metrics, overall_metrics = calculate_per_class_metrics(all_labels, all_preds, class_names)

    # 6. 打印结果
    print("测试集总体评价指标")
    for metric_name, value in overall_metrics.items():
        print(f"{metric_name}: {value}")

    print("每类中药材详细评价指标（按F1分数降序）")
    sorted_classes = sorted(per_class_metrics.items(), key=lambda x: x[1]["F1分数(F1-Score)"], reverse=True)
    print(
        f"{'排名':<4} {'类别索引':<6} {'类别名称':<20} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'总样本数':<8} {'正确数':<8}")
    for rank, (cls_name, metrics) in enumerate(sorted_classes, 1):
        print(
            f"{rank:<4} {metrics['类别索引']:<6} {cls_name:<20} {metrics['准确率(Accuracy)']:<10.4f} {metrics['精确率(Precision)']:<10.4f} {metrics['召回率(Recall)']:<10.4f} {metrics['F1分数(F1-Score)']:<10.4f} {metrics['总样本数']:<8} {metrics['正确预测数']:<8}")

    # 7. 保存结果
    save_dir = "./test_results"
    os.makedirs(save_dir, exist_ok=True)

    # 每类指标
    per_class_df = pd.DataFrame(list(per_class_metrics.values()))
    per_class_df.to_csv(os.path.join(save_dir, "per_class_metrics.csv"), index=False, encoding="utf-8-sig")

    # 总体指标
    overall_df = pd.DataFrame([overall_metrics])
    overall_df.to_csv(os.path.join(save_dir, "overall_metrics.csv"), index=False, encoding="utf-8-sig")

    # 分类报告
    report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(os.path.join(save_dir, "classification_report.csv"), encoding="utf-8-sig")

    # 混淆矩阵
    plot_confusion_matrix(all_labels, all_preds, class_names, os.path.join(save_dir, "confusion_matrix.png"))

    print(f"\n所有结果已保存至: {save_dir}")

    return {
        "per_class_metrics": per_class_metrics,
        "overall_metrics": overall_metrics,
        "preds": all_preds,
        "labels": all_labels,
        "class_names": class_names
    }


# 主函数
def main():
    # 配置
    config = {
        "model_path": r"C:\work\学位工作实验\方案一\方案代码\herb_train_checkpoints\best_herb_model.pth",
        "data_root": r"C:\work\学位工作实验\方案一\测试集",  # 测试集根目录
        "input_size": 224,
        "batch_size": 16,
        "num_classes": 10  # 你的类别数
    }

    # 执行测试
    test_results = test_model(
        model_path=config["model_path"],
        data_root=config["data_root"],
        input_size=config["input_size"],
        batch_size=config["batch_size"],
        num_classes=config["num_classes"]
    )

    print("\n测试完成！")


if __name__ == "__main__":
    main()
