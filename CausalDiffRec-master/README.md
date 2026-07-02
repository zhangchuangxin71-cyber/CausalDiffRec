# CausalDiffRec

基于因果不变性学习的扩散推荐系统，通过多环境扰动和语义锚点引导实现鲁棒的分布外（OOD）推荐。

![模型框架](model.png)

## 核心思想

传统的推荐系统在训练数据和测试数据分布一致时表现良好，但在面对流行度偏移、时间偏移等分布外场景时性能会急剧下降。CausalDiffRec 通过以下机制解决这一问题：

1. **多环境因果不变性学习** — 通过稀疏低秩图生成器构造 K 个扰动环境，最小化各环境损失的方差和均值，迫使模型学习在分布变化下保持不变的因果特征
2. **高斯扩散去噪** — 在隐空间中使用扩散模型逐步去噪，增强表示的质量和鲁棒性
3. **语义锚点引导** — 利用 LLM（Qwen2-1.5B）提取的文本语义特征作为锚点，约束跨环境的语义一致性，防止因果信号漂移
4. **环境推断（EVAE）** — 从 VGAE 编码的隐变量中推断环境表示，作为扩散模型的条件信号

## 模型架构

```
用户/物品交互图 → VGAE编码器 → 隐变量 z
                    ↓
        多环境图生成器 → {G_1, G_2, ..., G_K}
                    ↓
        语义锚点提取器 → 跨环境语义约束
                    ↓
        环境推断 (EVAE) → 环境嵌入
                    ↓
        扩散模型 (DNN) → 去噪隐变量
                    ↓
        因果权重 EMA → 节点级因果重要性
                    ↓
         LightGCN → 最终推荐分数
```

### 模块说明

| 模块 | 文件 | 功能 |
|------|------|------|
| VGAE 编码器 | `modules/VGAE.py` | 图卷积变分自编码器，支持 1/3 层 GCN |
| 扩散模型 | `modules/diffusion.py` | 高斯扩散过程，支持 linear/cosine/binomial 噪声调度 |
| DNN 解码器 | `modules/DNN.py` | 反向扩散网络，接受时间嵌入 + 环境条件 + 语义条件 |
| 环境生成器 | `modules/generator.py` | 低秩稀疏策略（O(K·n·r) 内存），避免 O(K·n²) |
| 环境推断 | `modules/environment_inference.py` | VAE 推断环境隐变量 |
| 语义锚点 | `modules/semantic_anchor.py` | GCN 提取语义锚点 + EMA 因果权重追踪 |
| LightGCN | `modules/rec_model.py` | 基于图卷积的协同过滤推荐头 |
| 工具函数 | `utils/` | 评估指标、数据处理、损失函数 |

## 环境要求

- Python 3.8+
- torch == 2.1.1+cu121
- torch_geometric == 2.5.3
- torchaudio == 2.1.1+cu121
- torchvision == 0.16.1+cu121
- dgl == 2.0.0+cu121
- numpy, scipy, scikit-learn
- transformers（LLM 特征提取时需要）

## 数据集

| 数据集 | 用户数 | 物品数 | 交互数 | 密度 |
|:------:|:-----:|:-----:|:-----:|:----:|
| Yelp2018 | 8,090 | 13,878 | 398,216 | 3.5×10⁻³ |
| Douban | 8,735 | 13,143 | 354,933 | 3.1×10⁻³ |

数据预处理：保留至少 25 次交互的用户，至少 50 次交互的物品，仅保留评分 ≥ 4 的正样本。

### 数据格式

支持两种数据划分方式：

- **四图划分**（推荐，用于 OOD 评估）：`train / val / iid_test / ood_test`
- **两图划分**（传统模式）：`train / test`

LLM 增强数据集（`yelp_llm`/`douban_llm`）使用 Qwen2-1.5B-Instruct 对物品和用户文本描述进行编码，生成语义增强的节点特征。

## 运行

### 基础训练

```bash
# Yelp2018（传统两图划分）
python train.py --dataset yelp2018

# Douban（传统两图划分）
python train.py --dataset douban
```

### LLM 语义增强 + OOD 评估

```bash
# Yelp LLM 增强版（四图划分，含 OOD 测试）
python train.py --dataset yelp_llm --epochs 100 --patience 10

# Douban LLM 增强版
python train.py --dataset douban_llm --epochs 100 --patience 10

# 禁用语义锚点（消融基线）
python train.py --dataset yelp_llm --no_semantic
```

### 快速实验（小数据集）

```bash
python train.py --dataset yelp_small --epochs 30
python train.py --dataset douban_small --epochs 30
```

### LLM 特征提取

```bash
cd data_process
python llm_feature_extract.py --model_path /path/to/Qwen2-1.5B-Instruct --target_dim 64
```

## 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | `yelp2018` | 数据集选择 |
| `--epochs` | `25` | 训练轮数 |
| `--num_envs` | `2` | 扰动环境数量 K |
| `--steps` | `100` | 扩散步数 |
| `--noise_schedule` | `linear-var` | 噪声调度策略 |
| `--semantic_dim` | `32` | 语义锚点特征维度 |
| `--lambda_sem` | `0.05` | 语义一致性损失权重 |
| `--ema_momentum` | `0.8` | 因果权重 EMA 动量 |
| `--causal_temperature` | `1.0` | 因果权重温度系数 |
| `--generator_rank` | `64` | 低秩生成器秩 r |
| `--gcn_layers` | `1` | VGAE 中 GCN 层数 |
| `--hidden1` | `8` | VGAE 隐层维度 |
| `--hidden2` | `8` | VGAE 输出维度 |
| `--no_semantic` | `False` | 禁用语义锚点模块 |
| `--patience` | `0` | 早停容忍轮数（0=禁用） |
| `--val_interval` | `1` | 验证间隔（轮） |
| `--reweight` | `True` | 扩散损失重加权 |

## 评估指标

- **Recall@K** (K=10, 20)
- **NDCG@K** (K=10, 20)
- **Precision@K** (K=10, 20)

支持 IID 测试集和 OOD 测试集（流行度偏移）的独立评估。

## 项目结构

```
CausalDiffRec-master/
├── train.py                    # 主训练脚本
├── parameters.py               # 超参数配置
├── logger.py                   # 日志模块
├── model.png                   # 模型框架图
├── modules/
│   ├── VGAE.py                 # 变分图自编码器
│   ├── diffusion.py            # 高斯扩散模型
│   ├── DNN.py                  # 反向扩散网络
│   ├── generator.py            # 多环境图生成器（低秩稀疏）
│   ├── environment_inference.py # 环境推断网络
│   ├── semantic_anchor.py      # 语义锚点 + 因果权重
│   └── rec_model.py            # LightGCN 推荐头
├── utils/
│   ├── evaulate.py             # 损失计算与评估
│   ├── input_data.py           # 数据加载
│   ├── preprocess.py           # 图预处理
│   └── util_loss.py            # 损失函数工具
├── data_process/
│   ├── llm_feature_extract.py  # LLM 文本特征提取
│   ├── feature_process.py      # 特征处理
│   ├── process_dgl.py          # DGL 数据转换
│   ├── process_douban_llm.py   # Douban LLM 数据处理
│   ├── process_yelp_llm.py     # Yelp LLM 数据处理
│   └── reduce_dataset.py       # 数据集裁剪
└── dataset/
    ├── yelp2018/               # Yelp 原始数据
    ├── douban/                 # Douban 原始数据
    ├── yelp_llm/               # Yelp LLM 增强数据
    ├── douban_llm/             # Douban LLM 增强数据
    └── */_small/               # 小规模实验数据
```

## 致谢

感谢以下工作的作者，本项目的部分代码实现借鉴了他们的工作：

- [DiffRec](https://github.com/YiyanXu/DiffRec) — 扩散推荐框架
- [GraphOOD-EERM](https://github.com/qitianwu/GraphOOD-EERM) — 图分布外泛化
- [SELFRec](https://github.com/Coder-Yu/SELFRec) — 自监督推荐
