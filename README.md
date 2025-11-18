# 免疫检查点阻断治疗反应预测 (ICBP)

基于多基础模型（Foundation Models）集成的深度学习模型，用于预测患者对免疫检查点阻断（Immune Checkpoint Blockade, ICB）药物的治疗反应。

## 📋 项目简介

本项目旨在通过集成多个单细胞基础模型的嵌入表示，预测癌症患者对免疫检查点阻断药物（如 PD-1/PD-L1 抑制剂）的治疗反应。模型使用注意力机制融合多个基础模型的细胞级嵌入，为个性化医疗决策提供支持。

## 🎯 研究目标

- 构建基于多基础模型集成的深度学习模型，预测患者对 ICB 治疗的反应
- 利用多个预训练基础模型的互补信息提升预测性能
- 通过注意力机制识别与治疗反应相关的关键细胞群体
- 为精准医疗和个性化治疗策略提供计算支持

## 🏗️ 模型架构

本项目采用 **多基础模型集成架构（FMCellEnsembleModel）**，具有以下特点：

### 核心组件

1. **多基础模型嵌入融合**：
   - 支持多个预训练基础模型的嵌入（如 scFoundation、scBERT、CellFM 等）
   - 每个基础模型提供不同维度的细胞级嵌入表示

2. **注意力池化机制（Attention Pooling）**：
   - 对每个基础模型的细胞嵌入进行注意力加权池化
   - 自动识别对预测任务重要的细胞群体
   - 生成患者级别的表示向量

3. **特征融合与分类**：
   - 将多个基础模型的池化表示拼接融合
   - 通过多层 MLP 进行分类预测

### 技术特点

- **多模态融合**：整合多个基础模型的互补信息
- **细胞级到患者级**：从细胞级嵌入聚合到患者级预测
- **可解释性**：注意力权重可用于识别关键细胞
- **端到端训练**：使用 PyTorch Lightning 框架实现

## 📁 项目结构

```
icbp/
├── README.md                 # 项目说明文档
├── config.yaml               # 配置文件（基础模型路径和维度）
├── train.py                  # 训练脚本
├── model.py                  # 模型定义（FMCellEnsembleModel）
├── dataModule.py             # 数据模块（MultiFMPatientCellDataModule）
├── utils.py                  # 工具函数
├── labels.csv                # 患者标签文件（patient_id, label）
└── lightning_logs/           # PyTorch Lightning 训练日志
    └── version_*/            # 版本化日志目录
        ├── hparams.yaml      # 超参数记录
        └── events.out.tfevents.*  # TensorBoard 日志
```

### 核心文件说明

- **train.py**: 主训练脚本，包含数据加载、模型初始化和训练流程
- **model.py**: `FMCellEnsembleModel` 类，实现多基础模型集成和注意力池化
- **dataModule.py**: `MultiFMPatientCellDataModule` 类，处理多基础模型嵌入数据的加载和划分
- **config.yaml**: 配置各个基础模型的嵌入路径和维度
- **utils.py**: 辅助函数，包括标签加载和数据处理工具

## 🔧 环境配置

### 系统要求

- Python >= 3.8
- CUDA >= 11.0 (用于 GPU 加速)
- HPC 环境支持 (Slurm) [[memory:7884026]]

### 主要依赖

- PyTorch >= 2.0
- PyTorch Lightning >= 2.0
- torchmetrics
- numpy
- pandas
- pyyaml

### 安装步骤

1. **进入项目目录**
```bash
cd /data/zilong/sirius/icbp
```

2. **创建虚拟环境**（可选）
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
```

3. **安装依赖**
```bash
pip install torch torchvision torchaudio
pip install lightning torchmetrics
pip install numpy pandas pyyaml
```

## 📊 数据要求

### 输入数据格式

模型需要以下数据：

1. **基础模型嵌入文件**
   - 格式：每个患者一个 `.npy` 文件
   - 文件命名：`{patient_id}.npy`（如 `P1.npy`, `P2.npy`）
   - 内容：细胞级嵌入矩阵，形状为 `[n_cells, embedding_dim]`
   - 存储位置：在 `config.yaml` 中为每个基础模型指定路径

2. **患者标签文件** (`labels.csv`)
   - 格式：CSV 文件，无表头
   - 列：`patient_id, label`
   - 示例：
     ```
     P1,0
     P2,1
     P3,1
     ```
   - `label`: 0 表示无响应，1 表示有响应

### 配置文件格式

`config.yaml` 示例：

```yaml
embeddings:
  scFoundation:
    path: /path/to/scFoundation_embeddings
    dim: 3072
  scbert:
    path: /path/to/scbert_embeddings
    dim: 192
  cellfm:
    path: /path/to/cellfm_embeddings
    dim: 512
```

### 数据组织

每个基础模型的嵌入目录应包含：
```
{embedding_path}/
├── P1.npy    # [n_cells_1, dim]
├── P2.npy    # [n_cells_2, dim]
├── P3.npy
└── ...
```

注意：不同患者可以有不同数量的细胞，模型会自动采样固定数量的细胞（默认 512 个）。

## 🚀 使用方法

### 训练模型

1. **准备数据**
   - 确保所有基础模型的嵌入文件已准备好，路径在 `config.yaml` 中配置
   - 确保 `labels.csv` 文件存在且格式正确

2. **配置参数**
   - 编辑 `config.yaml` 设置基础模型路径和维度
   - 在 `train.py` 中调整训练超参数：
     - `batch_size`: 批次大小（默认 4）
     - `num_workers`: 数据加载进程数（默认 8）
     - `sample_cells_per_patient`: 每个患者采样的细胞数（默认 512）
     - `val_split`, `test_split`: 验证集和测试集比例（默认各 0.15）
     - `max_epochs`: 最大训练轮数（默认 50）
     - `lr`: 学习率（默认 1e-3）

3. **运行训练**
   
   在 HPC 环境中，可以创建 Slurm 脚本提交作业：
   ```bash
   # 创建 train.slurm 文件
   #!/bin/bash
   #SBATCH --job-name=icbp_train
   #SBATCH --partition=a100  # 或其他可用队列
   #SBATCH --gres=gpu:1
   #SBATCH --cpus-per-task=8
   #SBATCH --mem=32G
   
   python train.py
   ```
   
   然后提交：
   ```bash
   sbatch train.slurm
   ```

4. **查看训练进度**
   - 使用 TensorBoard 查看训练日志：
     ```bash
     tensorboard --logdir lightning_logs/
     ```
   - 查看作业状态：
     ```bash
     squeue -u $USER
     sacct -j <job_id>
     ```

### 模型参数说明

在 `train.py` 中可以调整的主要参数：

- **数据模块参数**：
  - `batch_size`: 批次大小（建议根据 GPU 内存调整）
  - `num_workers`: 数据加载并行进程数
  - `sample_cells_per_patient`: 每个患者采样的细胞数（影响内存使用）

- **模型参数**：
  - `proj_dim`: 投影维度（默认 256）
  - `attn_dim`: 注意力维度（默认 128）
  - `hidden_dims`: MLP 隐藏层维度（默认 (512, 256)）
  - `lr`: 学习率（默认 1e-3）
  - `weight_decay`: 权重衰减（默认 1e-4）

- **训练器参数**：
  - `max_epochs`: 最大训练轮数
  - `precision`: 混合精度训练（"16-mixed"）
  - `log_every_n_steps`: 日志记录频率

## ⚙️ 配置说明

### config.yaml

配置文件定义各个基础模型的嵌入路径和维度：

```yaml
embeddings:
  scFoundation:
    path: /path/to/scFoundation_embeddings
    dim: 3072
  scbert:
    path: /path/to/scbert_embeddings
    dim: 192
  cellfm:
    path: /path/to/cellfm_embeddings
    dim: 512
```

### train.py 中的主要参数

- **数据模块参数**：
  - `batch_size`: 批次大小（默认 4）
  - `num_workers`: 数据加载进程数（默认 8）
  - `val_split`: 验证集比例（默认 0.15）
  - `test_split`: 测试集比例（默认 0.15）
  - `sample_cells_per_patient`: 每个患者采样细胞数（默认 512）

- **模型参数**：
  - `proj_dim`: 投影维度（默认 256）
  - `attn_dim`: 注意力维度（默认 128）
  - `hidden_dims`: MLP 隐藏层维度元组（默认 (512, 256)）
  - `dropout_proj`: 投影层 Dropout（默认 0.2）
  - `dropout_mlp`: MLP Dropout（默认 0.3）
  - `lr`: 学习率（默认 1e-3）
  - `weight_decay`: 权重衰减（默认 1e-4）
  - `pos_weight`: 类别不平衡权重（可选）

- **训练器参数**：
  - `max_epochs`: 最大训练轮数（默认 50）
  - `accelerator`: 加速器类型（"gpu" 或 "cpu"）
  - `devices`: GPU 数量（默认 1）
  - `precision`: 精度模式（"16-mixed" 用于混合精度）
  - `log_every_n_steps`: 日志记录频率（默认 10）

### 优化器配置

模型使用 AdamW 优化器和 ReduceLROnPlateau 学习率调度器：
- 当验证损失不再下降时，学习率会减半
- 耐心值（patience）为 5 个 epoch

## 📈 评估指标

模型在训练、验证和测试阶段自动计算以下指标：

- **AUC-ROC** (Area Under the ROC Curve)：接收者操作特征曲线下面积
- **准确率 (Accuracy)**：正确预测的样本比例

这些指标会在每个 epoch 结束时记录，并可以通过 TensorBoard 可视化查看。

### 查看训练结果

训练日志保存在 `lightning_logs/version_*/` 目录下，可以使用 TensorBoard 查看：

```bash
tensorboard --logdir lightning_logs/
```

在浏览器中打开显示的 URL（通常是 `http://localhost:6006`）即可查看训练曲线和指标变化。

## 🔍 模型工作原理

### 数据流程

1. **数据加载**：
   - 从 `labels.csv` 加载患者 ID 和标签
   - 根据 `config.yaml` 配置加载各个基础模型的嵌入文件
   - 对每个患者采样固定数量的细胞（默认 512 个）

2. **特征处理**：
   - 每个基础模型的细胞嵌入通过独立的编码器投影到统一维度
   - 使用注意力池化机制将细胞级特征聚合为患者级表示
   - 多个基础模型的患者级表示拼接融合

3. **分类预测**：
   - 融合后的特征通过多层 MLP 进行分类
   - 输出二分类 logits，使用 sigmoid 激活得到概率

### 注意力机制

模型使用注意力池化来自动识别对预测重要的细胞：
- 每个细胞获得一个注意力权重
- 权重高的细胞对最终预测贡献更大
- 可以通过 `model.last_attn` 访问注意力权重用于可解释性分析

## 🛠️ 故障排除

### 常见问题

1. **内存不足**：
   - 减小 `batch_size`
   - 减小 `sample_cells_per_patient`
   - 减少 `num_workers`

2. **数据加载错误**：
   - 检查 `config.yaml` 中的路径是否正确
   - 确保所有患者 ID 在所有基础模型目录中都有对应的 `.npy` 文件
   - 检查嵌入文件的维度是否与配置一致

3. **训练不收敛**：
   - 调整学习率
   - 检查类别不平衡，考虑使用 `pos_weight`
   - 增加训练轮数

## 📝 许可证

本项目仅用于研究目的，不可直接用于临床诊断或治疗决策。

## 🙏 致谢

- 感谢所有为免疫治疗研究做出贡献的研究者
- 本项目使用的开源库：PyTorch, PyTorch Lightning, torchmetrics

---

**注意**：本项目仅用于研究目的，不可直接用于临床诊断或治疗决策。



