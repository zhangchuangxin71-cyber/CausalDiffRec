# CausalDiffRec Phase 2 真实 LLM CoT 实验方案

## 日期: 2026-07-08
## 状态: 待执行

---

## 1. 背景与动机

### 1.1 上次实验结果

| 方案 | Val HR@20 | Val NDCG@20 | IID HR@20 | OOD HR@20 |
|------|-----------|-------------|-----------|-----------|
| Baseline (no_semantic) | **0.02372** | **0.01467** | 0.02191 | 0.00529 |
| Phase 2 (合成随机锚点) | 0.02257 | 0.01415 | 0.02191 | 0.00529 |

**Phase 2 未超越 Baseline 的根本原因**: 合成锚点由 `FrozenRandomProjection(随机20维向量)` 生成，不携带任何 LLM 因果知识。L_sem_cons 将扩散输出对齐到无意义的随机向量上，等于给模型加了噪声约束。

### 1.2 本次实验目标

1. 使用真实 Qwen2-1.5B-Instruct 的 CoT 推理生成有信息量的因果锚点
2. 通过超参数搜索找到最佳 `lambda_sem_cons` 和 `generator_prior_strength` 
3. 验证：**真实 LLM 因果锚点 > 无锚点（Baseline）> 合成随机锚点**

---

## 2. 实验设计

### 2.1 总体流程

```
Phase 1: 数据准备
├── Step 1: 生成差异化物品描述 (gen_item_descriptions.py)   [5 秒]
├── Step 2: Qwen2 CoT 因果推理 (llm_causal_reasoning.py)    [~30 分钟 @100 items]
├── Step 3: 构建语义锚点 (build_llm_anchors.py)             [10 秒]
└── Step 4: 计算边评分矩阵 (compute_edge_scores.py)         [2 分钟]
                         ↓
Phase 2: 超参数搜索
├── 网格搜索: lambda_sem_cons × generator_prior_strength
├── 固定参数: anchor_proj_dim=8, epochs=25
└── 每组合训练 ~6 分钟
                         ↓
Phase 3: 最佳组合 vs Baseline 完整对比
└── 25 epoch 完整训练 + IID/OOD 测试
```

### 2.2 数据集

**主实验数据集**: `yelp_llm_old_resplit`
- 5,850 用户, 9,846 物品
- 训练边: ~300K
- 有 IID + OOD (popularity shift) 测试集

**备选扩展**: `yelp_llm` 完整数据集
- 20,576 用户, 20,100 物品
- 仅当 old_resplit 结果显著且时间允许时进行

### 2.3 CoT 推理规模策略

| 阶段 | 物品数 | CoT 时间 | 数据增强 | 目的 |
|------|--------|---------|---------|------|
| **A. 快速验证** | 100 | ~30 min | 剩余用 fallback | 验证 CoT 管线正常 |
| **B. 中等规模** | 500 | ~2.5 h | 剩余用 fallback | 评估锚点质量上限 |
| **C. 全量 (可选)** | 9,846 | ~8 h | 全部 CoT | 最大信号 |

**默认执行阶段 A+B**（总计 ~3 小时），若时间/预算充裕则追加 C。

#### 关键改进: 差异化物品描述

上次实验中所有物品的描述模板完全相同:
```
Name: Business_0 | Categories: Restaurant | Location: Yelp Area | Rating: 4.0/5, 100 reviews
```

这导致即使运行 CoT，所有物品的因果属性也几乎相同。本次实验先用 `gen_item_descriptions.py` 为每个物品生成**差异化**的描述:
```
Item 0:    Categories: Italian Restaurant, Pizza | Location: Philadelphia, PA | Rating: 4.2/5, 15 reviews | outdoor seating
Item 500:  Categories: Coffee & Tea, Bakeries | Location: Portland, OR | Rating: 3.8/5, 180 reviews | vegetarian options
Item 1000: Categories: Seafood, Steakhouses | Location: Las Vegas, NV | Rating: 4.7/5, 350 reviews | live music on weekends
```

差异化基于 `item_idx % N` 分配到 25 种真实 Yelp 类别、15 个美国城市、20 个评分数量的确定性映射，确保 CoT 输出有真实差异。

### 2.4 对比方案矩阵

| 编号 | 方案 | 锚点来源 | Generator | L_sem_cons |
|------|------|---------|-----------|------------|
| **B0** | Baseline | 无 | 随机扰动 | 无 |
| **P1** | Phase 2 (合成, λ=0.1, p=0.3) | 合成随机 | LLM引导 | v2 |
| **P2** | Phase 2 (CoT 100, λ=0.05, p=0.3) | Qwen2 CoT | LLM引导 | v2 |
| **P3** | Phase 2 (CoT 100, λ=0.01, p=0.1) | Qwen2 CoT | LLM引导 | v2 |
| **P4** | Phase 2 (CoT 500, 最佳超参数) | Qwen2 CoT | LLM引导 | v2 |

### 2.5 超参数搜索空间

基于上次实验观察到的**过早饱和**问题（Epoch 11-25 指标完全冻结），本次搜索方向为**减弱约束**:

| 参数 | 搜索范围 | 默认值 | 方向 |
|------|---------|--------|------|
| `lambda_sem_cons` | {0.01, 0.05, 0.1} | 0.1 | 降低 → 给模型更多自由度 |
| `generator_prior_strength` | {0.1, 0.3} | 0.3 | 降低 → 减少 Generator 限制 |
| `anchor_proj_dim` | 8 (固定) | 8 | 与 env_emb 维度匹配 |

**搜索顺序**（顺序搜索，非网格）:

```
Round 1: 固定 prior_strength=0.3, 搜索 lambda ∈ {0.01, 0.05, 0.1}
         → 选出最佳 lambda*

Round 2: 固定 lambda*, 搜索 prior_strength ∈ {0.1, 0.3}
         → 选出最佳 (lambda*, prior_strength*)

Round 3 (可选): 固定最佳组合, 测试不同 random seed
```

总搜索量: 5 组 × 6 分钟 = ~30 分钟

---

## 3. 评估指标

### 3.1 主要指标
- **HR@20** (Hit Ratio @ top-20): 召回命中率
- **NDCG@20**: 归一化折损累计增益
- **OOD HR@20**: 分布外测试的命中率（衡量泛化能力）

### 3.2 次要指标
- Precision@20, Recall@20
- 训练损失曲线 (Rec_loss, L_sem_cons, EdgePriorLoss)
- 训练时间
- 验证集收敛速度（达到最佳 val NDCG 的 epoch 数）

### 3.3 成功标准

| 等级 | 条件 |
|------|------|
| 显著成功 | IID HR@20 相对 Baseline 提升 > 5% |
| 边际成功 | IID HR@20 提升 1-5% 或 OOD HR@20 显著提升 |
| 持平 | 与 Baseline 无显著差异 |
| 失败 | 低于 Baseline 且低于合成锚点 |

---

## 4. 消融实验计划

当找到最佳超参数组合后，进行消融分析量化每个组件的贡献:

| 消融 | 锚点 | 边引导 | L_sem_cons | 预期 |
|------|------|--------|------------|------|
| **Full** | CoT | 开 | v2 | 最佳 |
| **No Edge** | CoT | 关 | v2 | 略低 |
| **No L_sem** | CoT | 开 | 无 | 退化 |
| **Synthetic** | 随机 | 开 | v2 | 等于 P1 |

---

## 5. 执行步骤

### 5.1 Phase 1: 数据准备

```bash
# Step 1: 生成差异化物品描述
conda run -n zpp1 python preprocess/gen_item_descriptions.py \
    --dataset_dir ./dataset/yelp_llm_old_resplit

# Step 2: Qwen2 CoT 因果推理 (100 items)
conda run -n zpp1 python preprocess/llm_causal_reasoning.py \
    --model_path /media/p520/.../Qwen2-1.5B-Instruct \
    --dataset_info_path ./dataset/yelp_llm_old_resplit/dataset_info.json \
    --output_path ./dataset/yelp_llm_old_resplit/llm_causal_attrs_real.json \
    --max_items 100 \
    --device cuda

# Step 3: 构建语义锚点
conda run -n zpp1 python preprocess/build_llm_anchors.py \
    --causal_attrs_path ./dataset/yelp_llm_old_resplit/llm_causal_attrs_real.json \
    --dataset_info_path ./dataset/yelp_llm_old_resplit/dataset_info.json \
    --output_path ./dataset/yelp_llm_old_resplit/llm_semantic_anchors_real.pt

# Step 4: 计算边评分矩阵
conda run -n zpp1 python preprocess/compute_edge_scores.py \
    --anchor_path ./dataset/yelp_llm_old_resplit/llm_semantic_anchors_real.pt \
    --dataset_info_path ./dataset/yelp_llm_old_resplit/dataset_info.json \
    --output_path ./dataset/yelp_llm_old_resplit/llm_edge_scores_real.npz
```

### 5.2 Phase 2: 超参数搜索

```bash
# Round 1: 搜索 lambda (固定 prior_strength=0.3)
for lambda in 0.01 0.05 0.1; do
    python train.py --use_llm_anchors --lambda_sem_cons $lambda \
        --generator_prior_strength 0.3 \
        --llm_anchor_path .../llm_semantic_anchors_real.pt \
        --llm_edge_score_path .../llm_edge_scores_real.npz \
        --epochs 25
done

# Round 2: 搜索 prior_strength (固定最佳 lambda)
for prior in 0.1 0.3; do
    python train.py --use_llm_anchors --lambda_sem_cons <best> \
        --generator_prior_strength $prior \
        ... --epochs 25
done
```

### 5.3 Phase 3: 最终对比

```bash
# Baseline
python train.py --no_semantic --epochs 25

# Phase 2 Best (最佳超参数)
python train.py --use_llm_anchors --lambda_sem_cons <best> \
    --generator_prior_strength <best> ... --epochs 25
```

---

## 6. 预期结果与风险

### 6.1 预期结果

| 场景 | 预期 IID HR@20 | 预期 OOD HR@20 |
|------|---------------|---------------|
| Baseline | ~0.022 | ~0.005 |
| Phase 2 (CoT 100) | 0.022-0.026 | 0.005-0.007 |
| Phase 2 (CoT 500) | 0.024-0.028 | 0.006-0.008 |

### 6.2 风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|------|------|------|------|
| CoT 输出解析失败率高 | 中 | 锚点质量差 | fallback_causal_attrs 兜底 |
| 100 物品锚点不够区分 | 中 | 效果持平 Baseline | 扩展到 500 物品 |
| 过早饱和仍存在 | 高 | 退化为合成锚点水平 | 降低 lambda 到 0.01 |
| Qwen2 OOM | 低 | CoT 无法运行 | 减小 batch_size/max_tokens |
| GPU 被其他任务占用 | 低 | 训练变慢 | 监控 nvidia-smi |

### 6.3 关键成功因素

1. **物品描述差异化**: 使用 `gen_item_descriptions.py` 生成有区分度的输入
2. **CoT 质量**: Qwen2-1.5B-Instruct 的 CoT 推理温度 0.3 确保一致性，但维持一定多样性
3. **锚点规范化**: L2 normalize 所有锚点确保可比性
4. **约束强度**: lambda_sem_cons 从 0.01 开始搜索（上次 0.1 过强）

---

## 7. 时间估算

| 步骤 | 耗时 | 备注 |
|------|------|------|
| 差异化描述生成 | 5 秒 | 纯 Python 计算 |
| Qwen2 CoT (100 items) | 30 分钟 | ~18秒/item |
| 锚点构建 | 10 秒 | 矩阵运算 |
| 边评分计算 | 2 分钟 | 460K 边 × 余弦相似度 |
| 超参数搜索 (5 组) | 30 分钟 | 5 × 6 分钟 |
| 最终对比 (2 组) | 12 分钟 | 2 × 6 分钟 |
| **总计** | **~1.5 小时** | |

如扩展到 500 物品 CoT，额外 +2 小时。

---

## 8. 交付物

- [ ] `item_descriptions.json` — 差异化物品描述
- [ ] `llm_causal_attrs_real.json` — Qwen2 CoT 推理结果
- [ ] `llm_semantic_anchors_real.pt` — 真实 LLM 语义锚点
- [ ] `llm_edge_scores_real.npz` — 真实 LLM 边评分矩阵
- [ ] 超参数搜索结果表
- [ ] 最终 B0 vs P_best 对比报告
- [ ] (可选) 消融实验报告
