import os
import random
import time
import sys
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
import pandas as pd
from model import FeatureGCNTransformer

warnings.filterwarnings("ignore")

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False


# 1. 数据集加载
class ChineseHerbDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.image_paths = []
        self.labels = []

        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            img_paths = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir) if f.endswith((".jpg", ".png"))]
            random.shuffle(img_paths)
            total = len(img_paths)
            train_num = int(total * 0.95)
            if split == "train":
                selected = img_paths[:train_num]
            elif split == "val":
                selected = img_paths[train_num:]
            else:
                raise ValueError("split only support 'train' or 'val'!")

            # 数据校验：过滤损坏图片
            valid_paths = []
            for path in selected:
                try:
                    with Image.open(path) as img:
                        img.verify()  # 校验图片完整性
                    valid_paths.append(path)
                except:
                    print(f"跳过损坏图片: {path}")
                    continue
            self.image_paths.extend(valid_paths)
            self.labels.extend([self.class_to_idx[cls]] * len(valid_paths))

        print(f"[{split}] 加载了 {len(self.image_paths)} 张有效图片, {len(self.classes)} 个类别")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        try:
            img = Image.open(img_path).convert("RGB")
            # 校验图片尺寸，避免极端小图
            if img.size[0] < 32 or img.size[1] < 32:
                img = Image.new("RGB", (224, 224), color=(0, 0, 0))
        except Exception as e:
            print(f"加载图片 {img_path} 出错: {e}")
            img = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform is not None:
            img = self.transform(img)

        # 校验图片数据是否为NaN/Inf
        if torch.isnan(img).any() or torch.isinf(img).any():
            img = torch.zeros_like(img)

        return img, label


def get_transforms(input_size=216):
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAdjustSharpness(1.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.Lambda(lambda x: torch.clamp(x, -5.0, 5.0))
    ])
    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.Lambda(lambda x: torch.clamp(x, -5.0, 5.0))
    ])
    return train_transform, val_transform


# 工具函数：打印实时进度条
def print_progress(current, total, prefix='', suffix='', decimals=1, length=50, fill='█', print_end='\r'):
    percent = ("{0:." + str(decimals) + "f}").format(100 * (current / float(total)))
    filled_length = int(length * current // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    sys.stdout.write(f'\r{prefix} |{bar}| {percent}% {suffix}')
    sys.stdout.flush()
    if current == total:
        print(print_end)


# 计算每个类别的指标
def calculate_per_class_metrics(all_labels, all_preds, class_to_idx):
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    class_correct = np.zeros(num_classes)
    class_total = np.zeros(num_classes)
    for label, pred in zip(all_labels, all_preds):
        class_total[label] += 1
        if label == pred:
            class_correct[label] += 1
    acc_per_class = class_correct / np.maximum(class_total, 1)

    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)

    per_class_metrics = {}
    for idx in range(num_classes):
        cls_name = idx_to_class[idx]
        per_class_metrics[cls_name] = {
            "类别索引": idx,
            "准确率": acc_per_class[idx],
            "精确率": precision_per_class[idx],
            "召回率": recall_per_class[idx],
            "F1分数": f1_per_class[idx],
            "总样本数": int(class_total[idx]),
            "正确样本数": int(class_correct[idx])
        }

    macro_metrics = {
        "总体准确率": accuracy_score(all_labels, all_preds),
        "宏平均精确率": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "宏平均召回率": recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "宏平均F1": f1_score(all_labels, all_preds, average="macro", zero_division=0)
    }

    return per_class_metrics, macro_metrics, idx_to_class


# 2. 训练器类
class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, scheduler, device, save_dir="./checkpoints",
                 resume_path=None, grad_accum_steps=2):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.best_val_acc = 0.0
        self.start_epoch = 0
        self.scaler = None
        self.stop_training = False
        self.class_to_idx = train_loader.dataset.class_to_idx
        self.grad_accum_steps = grad_accum_steps
        self.batch_count = 0
        self.clip_norm = 1.0

        if resume_path and os.path.exists(resume_path):
            self._load_checkpoint(resume_path)
            print(f"从检查点恢复训练: {resume_path}, 起始轮次: {self.start_epoch}")

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_acc = checkpoint["最佳验证集总体准确率"]
        self.model = self.model.to(self.device)

    def _save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "最佳验证集总体准确率": self.best_val_acc,
            "class_to_idx": self.train_loader.dataset.class_to_idx
        }
        torch.save(checkpoint, os.path.join(self.save_dir, "latest_checkpoint.pth"))
        if is_best:
            torch.save(checkpoint, os.path.join(self.save_dir, "best_herb_model.pth"))
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, os.path.join(self.save_dir, f"epoch_{epoch + 1}_checkpoint.pth"))

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        epoch_start_time = time.time()
        total_batches = len(self.train_loader)
        self.optimizer.zero_grad()
        self.batch_count = 0

        last_valid_params = {k: v.clone() for k, v in self.model.state_dict().items()}

        print(f"开始训练轮次 [{epoch + 1}/{self.num_epochs}] (梯度累积步数: {self.grad_accum_steps})")

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            print_progress(
                current=batch_idx + 1,
                total=total_batches,
                prefix=f'轮次 [{epoch + 1}/{self.num_epochs}] 训练',
                suffix=f'批次 {batch_idx + 1}/{total_batches} | 已耗时: {time.time() - epoch_start_time:.2f}s',
                length=30
            )

            if self.stop_training:
                print(f"\n\n收到中断信号，停止轮次 [{epoch + 1}] 训练！")
                self._save_checkpoint(epoch)
                return total_loss / max(1, batch_idx), accuracy_score(all_labels, all_preds)

            images, labels = images.to(self.device), labels.to(self.device)
            self.batch_count += 1

            loss, preds = self.model(images, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n警告：批次 {batch_idx + 1} 损失为NaN/Inf，回滚参数！")
                self.model.load_state_dict(last_valid_params)  # 参数回滚
                self.optimizer.zero_grad()
                continue

            loss = loss / self.grad_accum_steps

            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)

            if self.batch_count % self.grad_accum_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
                # 更新有效参数
                last_valid_params = {k: v.clone() for k, v in self.model.state_dict().items()}

            loss_item = loss.item()
            if np.isnan(loss_item) or np.isinf(loss_item):
                loss_item = 0.0
            total_loss += loss_item * self.grad_accum_steps * images.size(0)

            preds = torch.clamp(preds, 0.0, 1.0)
            if torch.isnan(preds).any() or torch.isinf(preds).any():
                preds = torch.zeros_like(preds)

            all_preds.extend(torch.argmax(preds, dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if (batch_idx + 1) % 50 == 0:
                torch.cuda.empty_cache()

        # 处理剩余未累积的梯度
        if self.batch_count % self.grad_accum_steps != 0 and not torch.isnan(loss):
            self.optimizer.step()
            self.optimizer.zero_grad()

        # 计算指标
        epoch_train_time = time.time() - epoch_start_time
        if len(all_labels) == 0 or len(all_preds) == 0:
            avg_loss = 0.0
            train_acc = 0.0
        else:
            per_class_metrics, macro_metrics, idx_to_class = calculate_per_class_metrics(
                all_labels, all_preds, self.class_to_idx
            )
            avg_loss = total_loss / len(self.train_loader.dataset)
            train_acc = macro_metrics['总体准确率']

            print(f"训练总耗时: {epoch_train_time:.2f}s")
            print(f"损失={avg_loss:.4f}, 总体准确率={macro_metrics['总体准确率']:.4f}, "
                  f"宏平均精确率={macro_metrics['宏平均精确率']:.4f}, 宏平均召回率={macro_metrics['宏平均召回率']:.4f}, 宏平均F1={macro_metrics['宏平均F1']:.4f}")

            sorted_cls = sorted(per_class_metrics.items(), key=lambda x: x[1]['准确率'], reverse=True)
            print(f"\n训练集准确率 Top 5 类别:")
            for cls_name, metrics in sorted_cls[:5]:
                print(f"  {cls_name}: {metrics['准确率']:.4f}")
            print(f"训练集准确率 Bottom 5 类别:")
            for cls_name, metrics in sorted_cls[-5:]:
                print(f"  {cls_name}: {metrics['准确率']:.4f}")

        torch.cuda.empty_cache()
        return avg_loss, train_acc

    @torch.no_grad()
    def evaluate(self, epoch):
        self.model.eval()
        all_preds = []
        all_labels = []
        val_start_time = time.time()
        total_val_batches = len(self.val_loader)

        print(f"开始验证 - 轮次 [{epoch + 1}/{self.num_epochs}]")

        for batch_idx, (images, labels) in enumerate(self.val_loader):
            print_progress(
                current=batch_idx + 1,
                total=total_val_batches,
                prefix=f'轮次 [{epoch + 1}/{self.num_epochs}] 验证',
                suffix=f'批次 {batch_idx + 1}/{total_val_batches} | 已耗时: {time.time() - val_start_time:.2f}s',
                length=30
            )

            images, labels = images.to(self.device), labels.to(self.device)
            # 验证时禁用混合精度
            preds = self.model(images)

            # 限制preds范围
            preds = torch.clamp(preds, 0.0, 1.0)
            if torch.isnan(preds).any() or torch.isinf(preds).any():
                preds = torch.zeros_like(preds)

            all_preds.extend(torch.argmax(preds, dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if (batch_idx + 1) % 50 == 0:
                torch.cuda.empty_cache()

        # 空值校验
        if len(all_labels) == 0 or len(all_preds) == 0:
            val_acc = 0.0
        else:
            per_class_metrics, macro_metrics, idx_to_class = calculate_per_class_metrics(
                all_labels, all_preds, self.class_to_idx
            )
            val_time = time.time() - val_start_time
            val_acc = macro_metrics['总体准确率']

            print(f"验证总耗时: {val_time:.2f}s")
            print(f"总体准确率={macro_metrics['总体准确率']:.4f}, 宏平均精确率={macro_metrics['宏平均精确率']:.4f}, "
                  f"宏平均召回率={macro_metrics['宏平均召回率']:.4f}, 宏平均F1={macro_metrics['宏平均F1']:.4f}")
            print(f"当前最佳验证集总体准确率: {self.best_val_acc:.4f}")

            # 保存类别指标CSV
            cls_metrics_list = []
            for cls_name, metrics in per_class_metrics.items():
                metrics["类别名称"] = cls_name
                cls_metrics_list.append(metrics)
            df = pd.DataFrame(cls_metrics_list)
            csv_path = os.path.join(self.save_dir, f"epoch_{epoch + 1}_val_class_metrics.csv")
            df.to_csv(csv_path, index=False, encoding="utf-8")
            print(f"\n每类别指标已保存至: {csv_path}")

            # 保存最佳模型
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                print(f"\n最佳模型已更新！新的最佳验证集总体准确率: {self.best_val_acc:.4f}")
            self._save_checkpoint(epoch, is_best)

        torch.cuda.empty_cache()
        return val_acc

    def train(self, num_epochs):
        self.num_epochs = num_epochs
        total_train_start = time.time()
        total_epochs_to_run = num_epochs - self.start_epoch

        print(f"训练配置")
        print(f"总轮次: {num_epochs} | 起始轮次: {self.start_epoch + 1}")
        print(f"剩余训练轮次: {total_epochs_to_run} | 设备: {self.device}")
        print(
            f"批次大小: {self.train_loader.batch_size} | 梯度累积步数: {self.grad_accum_steps} | 有效批次大小: {self.train_loader.batch_size * self.grad_accum_steps}")
        print(f"梯度裁剪阈值: {self.clip_norm} | 混合精度训练: 禁用")

        for epoch in range(self.start_epoch, num_epochs):
            if self.stop_training:
                print(f"\n训练在轮次 [{epoch + 1}] 被中断")
                print(f"最新检查点已保存至: {os.path.join(self.save_dir, 'latest_checkpoint.pth')}")
                break

            epoch_progress = (epoch - self.start_epoch + 1) / total_epochs_to_run * 100
            print(f"整体训练进度: {epoch_progress:.1f}% (轮次 {epoch + 1}/{num_epochs})")

            train_loss, train_acc = self.train_one_epoch(epoch)

            if np.isnan(train_loss) and epoch > 5:
                print(f"\n轮次 {epoch + 1} 损失持续为NaN，停止训练！")
                self.stop_training = True
                self._save_checkpoint(epoch)
                break

            val_acc = self.evaluate(epoch)

            self.scheduler.step()

            print(f"轮次 [{epoch + 1}] 最终总结")
            print(f"训练损失: {train_loss:.4f} | 训练集总体准确率: {train_acc:.4f}")
            print(f"验证集总体准确率: {val_acc:.4f} | 当前学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"目前最佳验证集总体准确率: {self.best_val_acc:.4f}")
            print("-" * 80)

        total_train_time = time.time() - total_train_start
        hours = int(total_train_time // 3600)
        minutes = int((total_train_time % 3600) // 60)
        seconds = int(total_train_time % 60)

        print(f"训练完成！")
        print(f"总训练耗时: {hours}小时 {minutes}分钟 {seconds}秒")
        print(f"最佳验证集总体准确率: {self.best_val_acc:.4f}")
        print(f"最新检查点: {os.path.join(self.save_dir, 'latest_checkpoint.pth')}")
        print(f"最佳模型: {os.path.join(self.save_dir, 'best_herb_model.pth')}")


# 3. 主训练函数
def main(resume_training=False):
    # 配置参数
    config = {
        "data_root": r"/home/UserData/xh/data/Experiment_One/Chinese_medicinal_herbs",
        "input_size": 224,
        "num_classes": 10,
        "batch_size": 16,
        "grad_accum_steps": 1,
        "num_epochs": 100,
        "lr": 3e-5,
        "weight_decay": 1e-5,
        "save_dir": "./herb_train_checkpoints",
        "resume_path": os.path.join("./herb_train_checkpoints", "latest_checkpoint.pth")
    }

    # 固定随机种子
    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    set_seed()

    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GiB")
        torch.cuda.empty_cache()

    # 1. 加载数据集
    train_transform, val_transform = get_transforms(config["input_size"])
    train_dataset = ChineseHerbDataset(config["data_root"], split="train", transform=train_transform)
    val_dataset = ChineseHerbDataset(config["data_root"], split="val", transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0 if os.name == "nt" else 2,
        pin_memory=True if device.type == "cuda" else False,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"] * 2,
        shuffle=False,
        num_workers=0 if os.name == "nt" else 2,
        pin_memory=True if device.type == "cuda" else False
    )

    # 2. 初始化模型
    model = FeatureGCNTransformer(
        num_classes=config["num_classes"],
        hidden_dim=256,
        window_size=4,
        num_heads=2,
        dropout_rate=0.1
    )

    # 3. 初始化优化器与调度器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
        eps=1e-8
    )
    # 核心修复：改用更平缓的学习率调度器
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=10,
        gamma=0.8,
        verbose=True  # 打印学习率变化
    )

    # 4. 初始化训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=config["save_dir"],
        resume_path=config["resume_path"] if resume_training else None,
        grad_accum_steps=config["grad_accum_steps"]
    )

    # 5. 启动训练
    trainer.train(num_epochs=config["num_epochs"])


if __name__ == "__main__":
    main(resume_training=False)