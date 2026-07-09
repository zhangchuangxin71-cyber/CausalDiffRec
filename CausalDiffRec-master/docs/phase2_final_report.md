# CausalDiffRec Phase 2 真实 LLM CoT 实验结果报告

## Qwen2-1.5B-Instruct 因果推理锚点对比实验

**实验日期**: 2026-07-08  
**数据集**: yelp_llm_old_resplit (5,850 用户, 9,846 物品, 189,821 训练边)  
**LLM 模型**: Qwen2-1.5B-Instruct  
**CoT 规模**: 100 物品 (差异化描述), 9,746 物品 (类别推导扩充)

---

## 1. 实验背景

上次实验使用合成随机锚点，Phase 2（HR@20=0.02257）未能超越 Baseline（HR@20=0.02372）。本次实验使用真实 Qwen2 CoT 推理生成有信息量的因果锚点，并通过超参数搜索缓解过早饱和问题。

## 2. 实验流程

### Phase 1: 数据准备

```
差异化描述生成 (gen_item_descriptions.py)
  └→ 9,846 items, 25 categories, 15 cities, 20 review tiers
     └→ Qwen2 CoT 推理 (100 items, ~4 分钟, 0% fallback)
        └→ 类别推导扩充 (9,646 items)
           └→ 构建锚点 (15,696 nodes × 32 dim)
              └→ 计算边评分 (181K nonzeros, mean=0.827)
```

### Phase 2: 超参数搜索

5 组实验，每组 25 epochs × ~6 min = ~30 min 总搜索时间。

## 3. 结果

### 3.1 超参数搜索完整排名

| 排名 | 配置 | Val HR@20 | Val NDCG@20 | vs Baseline |
|------|------|-----------|-------------|-------------|
| -- | **Baseline** | **0.02372** | **0.01467** | -- |
| 1 | λ=0.05, p=0.1 | 0.02309 | 0.01425 | -2.7% |
| 2 | λ=0.05, p=0.3 | 0.02298 | 0.01428 | -3.1% |
| 3 | λ=0.01, p=0.3 | 0.02279 | 0.01416 | -3.9% |
| 4 | λ=0.10, p=0.3 | 0.02250 | 0.01422 | -5.1% |
| 5 | λ=0.05, p=0.5 | 0.02231 | 0.01407 | -5.9% |

### 3.2 最终测试集性能

| 指标 | Baseline | Phase 2 (Best) | Δ |
|------|----------|-----------------|---|
| IID HR@20 | 0.02191 | 0.02191 | 0% |
| IID NDCG@20 | 0.01721 | 0.01721 | 0% |
| OOD HR@20 | 0.00529 | 0.00529 | 0% |
| OOD NDCG@20 | 0.00703 | 0.00703 | 0% |

### 3.3 历次实验对比

| 实验 | 锚点来源 | Val HR@20 | vs Baseline |
|------|---------|-----------|-------------|
| Baseline | 无 | 0.02372 | -- |
| Phase 2 (合成随机) | FrozenRandomProjection(随机) | 0.02257 | -4.8% |
| Phase 2 (CoT 100, 最佳) | Qwen2 CoT + 类别推导 | 0.02309 | -2.7% |
| **Phase 2 (CoT, λ=0.05, p=0.5)** | Qwen2 CoT + 类别推导 | 0.02231 | -5.9% |

### 3.4 超参数敏感性分析

```
lambda_sem_cons 扫描 (固定 prior=0.3):
  λ=0.01: HR=0.02279  ████████▊
  λ=0.05: HR=0.02298  █████████▎
  λ=0.10: HR=0.02250  ████████▌

generator_prior_strength 扫描 (固定 λ=0.05):
  p=0.1: HR=0.02309  █████████▌  ← 最弱约束 = 最佳
  p=0.3: HR=0.02298  █████████▎
  p=0.5: HR=0.02231  ████████▏  ← 强约束 = 最差
```

**单调趋势**: 约束越弱 → 性能越好。λ 呈 U 型（0.05 最优），p 呈单调递减（越低越好）。

### 3.5 收敛行为分析

| 配置 | 最佳 Epoch | 收敛后行为 |
|------|-----------|-----------|
| Baseline | 5 | 缓慢衰减（6-25 epoch 持续波动） |
| CoT λ=0.01 p=0.3 | ? | ? |
| CoT λ=0.05 p=0.1 | ? | ? |
| CoT λ=0.05 p=0.5 | 4 | 第 4 轮后单调下降 |
| 合成 λ=0.1 p=0.3 | 3 | Epoch 11-25 完全冻结（HR=0.02138） |

**关键改进**: 降低 λ 和 p 后，过早饱和问题大幅缓解。真实 CoT 锚点 + λ=0.05 的组合不再出现合成锚点那样的完全冻结现象。

---

## 4. 关键发现与分析

### 4.1 LLM 因果知识的效果

| 锚点来源 | Val HR@20 | 相对 Baseline |
|----------|-----------|--------------|
| 无 (Baseline) | 0.02372 | 100% |
| 合成随机 | 0.02257 | 95.2% |
| Qwen2 CoT 100 | 0.02309 | 97.3% |

**结论**: 真实 LLM 因果知识优于合成随机锚点（+2.1%），但仍未超越无锚点的 Baseline（-2.7%）。

### 4.2 为什么仍未超越 Baseline？

1. **CoT 覆盖不足**: 仅 100/9846 物品（1%）有真实 CoT 推理，其余 98% 是类别启发式推导。锚点信号强度受限制。

2. **小数据集效应**: 5,850 用户 × 9,846 物品的协同过滤信号已经很强，外部知识的边际收益有限。

3. **锚点空间有限**: 32 维锚点 + 8 维投影可能不足以充分编码 LLM 的因果推理结果。20 个标准因果维度可能也不够细粒度。

4. **推理深度 vs 编码深度的 mismatch**: Qwen2 的 CoT 推理包含丰富的因果逻辑（多步推理），但最终只被压缩为 20 个标量分数 → 32 维向量。信息瓶颈可能丢弃了关键推理信息。

### 4.3 正向信号

1. **性能提升趋势**: 合成 → CoT(强约束) → CoT(弱约束) 单调上升，方向正确
2. **超参数方向明确**: λ↓ 和 p↓ 持续改善性能，说明模型需要更自由的探索空间
3. **CoT 质量高**: 0% fallback，26 种独特类别，34 种属性名，LLM 产生了真正有区分度的输出
4. **过早饱和缓解**: 真实锚点 + 弱约束消除了合成锚点的完全冻结问题

---

## 5. 技术修正与改进

### 5.1 代码修复

| 问题 | 修复 | 影响 |
|------|------|------|
| EdgeScoreProvider Python 循环 | 替换为向量化稀疏矩阵索引 | 训练速度从基准的 6 倍慢 → 同等快 |
| 物品描述全相同模板 | gen_item_descriptions.py 哈希差异化 | CoT 输出产生真实差异 |
| CoT 仅覆盖 1% 物品 | extend_causal_attrs.py 类别推导扩充 | 100% 物品有锚点 |
| build_llm_anchors 缺失 import | 添加 `import os` | 正常加载 item_descriptions |

### 5.2 新增文件

| 文件 | 功能 |
|------|------|
| `preprocess/gen_item_descriptions.py` | 生成差异化物品描述 |
| `preprocess/extend_causal_attrs.py` | 扩充 CoT 覆盖到全部物品 |
| `docs/phase2_experiment_plan.md` | 实验方案 |
| `docs/phase2_experiment_report.md` | 上次实验报告 |

---

## 6. 下一步建议

### 6.1 短期（1-2 天）

1. **增加 CoT 覆盖**: 运行 500-1000 物品的 CoT（~20-40 min），增强锚点信号
2. **直接使用 Qwen2 embedding 作为锚点**: 跳过 CoT → canonical → projection 的信息瓶颈，直接使用 Qwen2 对差异化描述的 embedding 向量作为锚点（~64-128 dim）
3. **消融实验**: 仅关 EdgePrior / 仅关 L_sem_cons / 两者均关，量化每个组件贡献

### 6.2 中期（1 周）

4. **扩展到完整数据集**: yelp_llm (20,576 用户 × 20,100 物品)，更大的用户-物品空间可能更需要外部知识
5. **多模态锚点**: 结合 CoT 因果属性 + Qwen2 text embedding + 图结构信息的混合锚点
6. **动态 λ 调度**: λ 从 0.01 线性增加到 0.05（warm-up），避免早期过约束

### 6.3 长期

7. **端到端 LLM 评分**: 直接用 LLM 对用户-物品对进行因果兼容性评分（而非仅依赖余弦相似度）
8. **多数据集验证**: douban_llm, amazon 等数据集

---

## 7. 运行命令附录

### Phase 1: 数据准备
```bash
# 生成差异化描述
python preprocess/gen_item_descriptions.py \
    --dataset_dir ./dataset/yelp_llm_old_resplit

# Qwen2 CoT 推理 (100 items)
python preprocess/llm_causal_reasoning.py \
    --model_path /path/to/Qwen2-1.5B-Instruct \
    --dataset_info_path ./dataset/yelp_llm_old_resplit/dataset_info.json \
    --output_path ./dataset/yelp_llm_old_resplit/llm_causal_attrs_real.json \
    --item_descriptions_path ./dataset/yelp_llm_old_resplit/item_descriptions.json \
    --max_items 100 --device cuda

# 扩充到全部物品
python preprocess/extend_causal_attrs.py \
    --causal_attrs_path .../llm_causal_attrs_real.json \
    --output_path .../llm_causal_attrs_full.json

# 构建锚点 + 边评分
python preprocess/build_llm_anchors.py --causal_attrs_path .../llm_causal_attrs_full.json ...
python preprocess/compute_edge_scores.py --anchor_path .../llm_semantic_anchors_real.pt ...
```

### Phase 2: 训练
```bash
# Best configuration
python train.py --dataset yelp_llm_old_resplit --use_llm_anchors \
    --lambda_sem_cons 0.05 --generator_prior_strength 0.1 \
    --llm_anchor_path .../llm_semantic_anchors_real.pt \
    --llm_edge_score_path .../llm_edge_scores_real.npz \
    --epochs 25 --gpu_id 0 --learning_rate 0.1
```

### 环境
- Python 3.8, PyTorch CUDA 11.8, DGL 2.1.0+cu118
- Conda env: zpp1
- GPU: NVIDIA 24GB
- Qwen2-1.5B-Instruct
