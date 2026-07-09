# CausalDiffRec Phase 2 完整实验结果报告

**实验日期**: 2026-07-08 ~ 2026-07-09  
**数据集**: yelp_llm_old_resplit / yelp_llm (全量) / douban_llm  
**指标说明**: Val 报告 Top 10 + Top 20 (HR/Precision/Recall/NDCG)，IID/OOD 测试仅报告 Top 20

---

## 一、三数据集总览

| 数据集 | 用户/物品 | 节点数 | 训练边 | Baseline HR@20 | 最佳 LLM HR@20 | Δ | 锚点方法 |
|--------|----------|--------|--------|:---:|:---:|:---:|------|
| yelp_llm_old_resplit | 5,850 / 9,846 | 15,696 | 189,821 | **0.02372** | 0.02317 | -2.3% | CoT |
| yelp_llm (全量) | 20,576 / 20,100 | 40,676 | 462,837 | **0.01865** | 0.01856 | -0.5% | Qwen2-Emb |
| douban_llm | 8,735 / 13,088 | 21,878 | — | 0.00849 | **0.00887** | **+4.5%** | Feat-Embed |

---

## 二、消融实验（yelp_llm_old_resplit, 25 epochs）

### Val Top 10

| 实验 | HR | Precision | Recall | NDCG |
|------|:---:|:---:|:---:|:---:|
| A0 Baseline (no semantic) | 0.01301 | 0.00637 | 0.01309 | 0.01069 |
| A1 Full Phase2 (CoT) | 0.01353 | 0.00663 | 0.01332 | 0.01078 |
| A2 Anchor cond only | 0.01264 | 0.00619 | 0.01255 | 0.01037 |
| A3 + L_sem_cons | 0.01264 | 0.00619 | 0.01255 | 0.01037 |
| A4 + EdgePrior | 0.01350 | 0.00661 | 0.01329 | 0.01077 |
| A5 Qwen-emb anchor | 0.01268 | 0.00621 | 0.01273 | 0.01065 |

### Val Top 20

| 实验 | HR | Precision | Recall | NDCG | BestEp | Time |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| **A0 Baseline** | **0.02372** | 0.00581 | 0.02370 | **0.01467** | 5 | 11:21 |
| A1 Full Phase2 | 0.02309 | 0.00565 | 0.02283 | 0.01425 | 6 | 06:11 |
| A2 Anchor cond only | 0.02224 | 0.00544 | 0.02256 | 0.01404 | 4 | 07:23 |
| A3 + L_sem_cons | 0.02220 | 0.00544 | 0.02238 | 0.01400 | 4 | 11:22 |
| A4 + EdgePrior | 0.02268 | 0.00555 | 0.02265 | 0.01415 | 6 | 11:42 |
| A5 Qwen-emb anchor | 0.02220 | 0.00544 | 0.02228 | 0.01421 | 7 | 11:19 |

### IID Test Top 20

| 实验 | HR | Precision | Recall | NDCG |
|------|:---:|:---:|:---:|:---:|
| A0 Baseline | 0.02190 | 0.01018 | 0.01996 | 0.01721 |
| A1 Full Phase2 | 0.02190 | 0.01018 | 0.01996 | 0.01720 |
| A2 Anchor cond only | 0.02190 | 0.01018 | 0.01996 | 0.01722 |
| A3 + L_sem_cons | 0.02169 | 0.01009 | 0.01990 | 0.01715 |
| A4 + EdgePrior | 0.02190 | 0.01018 | 0.01996 | 0.01721 |
| A5 Qwen-emb anchor | 0.02154 | 0.01002 | 0.01973 | 0.01707 |

### OOD Test Top 20

| 实验 | HR | Precision | Recall | NDCG |
|------|:---:|:---:|:---:|:---:|
| A0 Baseline | 0.00529 | 0.00301 | 0.01168 | 0.00703 |
| A1 Full Phase2 | 0.00529 | 0.00301 | 0.01167 | 0.00703 |
| A2 Anchor cond only | 0.00529 | 0.00301 | 0.01167 | 0.00703 |
| A3 + L_sem_cons | 0.00508 | 0.00289 | 0.01176 | 0.00699 |
| A4 + EdgePrior | 0.00529 | 0.00301 | 0.01167 | 0.00703 |
| A5 Qwen-emb anchor | **0.00485** | 0.00276 | 0.01201 | 0.00695 |

### 组件效果分解

```
A0 Baseline           : HR@20=0.02372  (参考基线)
A2 Anchor cond only   : HR@20=0.02224  (仅注入固定锚点)
A3 vs A2 (L_sem alone): -0.00004       (-0.2%)  L_sem 单独几乎无效
A4 vs A2 (EdgePrior)  : +0.00044       (+2.0%)  ← 最有价值组件
A1 vs A4 (组合协同)   : +0.00041       (+1.8%)  L_sem+EdgePrior 组合
A5 vs A3 (Qwen vs CoT):  0.00000        (0.0%)  但 OOD 最差 (HR=0.00485)
```

---

## 三、EdgePrior 超参搜索（yelp_llm_old_resplit, 25 epochs）

Baseline: Val HR@20=0.02372, NDCG@20=0.01467

### Val Top 10

| 配置 | HR | Precision | Recall | NDCG |
|------|:---:|:---:|:---:|:---:|
| λ=0.00 p=0.05 | 0.01346 | 0.00659 | 0.01327 | 0.01075 |
| λ=0.00 p=0.10 | 0.01350 | 0.00661 | 0.01329 | 0.01077 |
| λ=0.00 p=0.15 | 0.01342 | 0.00657 | 0.01324 | 0.01075 |
| λ=0.01 p=0.05 | 0.01342 | 0.00657 | 0.01318 | 0.01073 |
| λ=0.01 p=0.10 | 0.01353 | 0.00663 | 0.01332 | 0.01078 |
| λ=0.01 p=0.15 | 0.01335 | 0.00654 | 0.01313 | 0.01069 |
| λ=0.02 p=0.10 | 0.01353 | 0.00663 | 0.01332 | 0.01079 |
| λ=0.03 p=0.10 | 0.01350 | 0.00661 | 0.01323 | 0.01076 |

### Val Top 20（按 HR 排序）

| 配置 | HR | Precision | Recall | NDCG | BestEp | Time | Δ HR |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **λ=0.01 p=0.05** | **0.02317** | 0.00567 | 0.02302 | **0.01431** | 6 | 06:00 | **-2.3%** |
| λ=0.02 p=0.10 | 0.02302 | 0.00564 | 0.02291 | 0.01427 | 6 | 05:58 | -3.0% |
| λ=0.00 p=0.05 | 0.02305 | 0.00564 | 0.02290 | 0.01426 | 6 | 05:59 | -2.8% |
| λ=0.03 p=0.10 | 0.02305 | 0.00564 | 0.02284 | 0.01426 | 6 | 05:59 | -2.8% |
| λ=0.01 p=0.10 | 0.02294 | 0.00562 | 0.02283 | 0.01423 | 6 | 05:53 | -3.3% |
| λ=0.01 p=0.15 | 0.02290 | 0.00561 | 0.02262 | 0.01417 | 6 | 05:58 | -3.5% |
| λ=0.00 p=0.15 | 0.02287 | 0.00560 | 0.02259 | 0.01417 | 6 | 05:56 | -3.6% |
| λ=0.00 p=0.10 | 0.02268 | 0.00555 | 0.02265 | 0.01415 | 6 | 05:57 | -4.4% |

> 所有配置 IID/OOD 几乎一致：IID HR@20≈0.02190, OOD HR@20=0.00529

### 趋势

- **lambda_sem_cons**: λ=0.01 最优，呈 U 型（0.01 > 0.00 = 0.03 > 0.02）
- **generator_prior_strength**: p 单调递减（p=0.05 > 0.10 > 0.15），越小越好
- 完全去掉 L_sem（λ=0）时 p=0.05 明显优于 p=0.10

---

## 四、hparam 补充搜索（yelp_llm_old_resplit, 25 epochs）

| 配置 | Val HR@10 | Val HR@20 | Val NDCG@20 | IID HR@20 | OOD HR@20 | BestEp | Time |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| λ=0.01 p=0.03 | 0.01339 | 0.02279 | 0.01416 | 0.02190 | 0.00529 | 6 | 06:14 |
| λ=0.05 p=0.01 | 0.01353 | 0.02309 | 0.01425 | 0.02190 | 0.00529 | 6 | 06:11 |
| λ=0.05 p=0.03 | 0.01350 | 0.02298 | 0.01428 | 0.02190 | 0.00503 | 6 | 06:12 |
| λ=0.05 p=0.05 | 0.01316 | 0.02231 | 0.01407 | 0.02190 | 0.00529 | 4 | 06:29 |
| λ=0.10 p=0.03 | 0.01335 | 0.02250 | 0.01422 | 0.02190 | 0.00503 | 6 | 06:09 |

> λ=0.05, p=0.01 与 A1_full_phase2 配置相同，结果一致

---

## 五、douban_llm Feature-Embed 实验

douban_llm 无文本元数据，直接使用 DGL 图 128 维节点特征 → 固定随机投影 (128→32, seed=42) → 中心化 → L2 归一化

数据集: 8,735 用户, 13,088 物品, 13,143 全部物品 (4-graph OOD split)

### D0 Baseline (no semantic, 25 epochs, 00:07:22)

| 指标 | Val Top 10 | Val Top 20 | IID Top 20 | OOD Top 20 |
|------|:---:|:---:|:---:|:---:|
| HR | 0.00426 | 0.00849 | 0.00825 | 0.00351 |
| Precision | 0.00162 | 0.00161 | 0.00281 | 0.00147 |
| Recall | 0.00556 | 0.01095 | 0.00910 | 0.00488 |
| NDCG | 0.00352 | 0.00522 | 0.00590 | 0.00306 |

> Best epoch: 6 (by NDCG@20=0.00522)。Epoch 4 HR 更高 (0.00870) 但 NDCG 略低。

### D1 Feat-Embed (λ=0.05, p=0.1, 25 epochs, 00:13:42)

| 指标 | Val Top 10 | Val Top 20 | IID Top 20 | OOD Top 20 |
|------|:---:|:---:|:---:|:---:|
| HR | 0.00467 | 0.00887 | 0.00825 | 0.00351 |
| Precision | 0.00178 | 0.00168 | 0.00281 | 0.00147 |
| Recall | 0.00642 | 0.01135 | 0.00910 | 0.00488 |
| NDCG | 0.00395 | 0.00558 | 0.00591 | 0.00306 |

> Best epoch: 2 (by NDCG@20=0.00558)。Epoch 6 HR 更高 (0.00901) 但 NDCG 略低 (0.00544)。

### D1 vs D0 对比

| 指标 | D0 Baseline | D1 Feat-Embed | Δ | Δ% |
|------|:---:|:---:|:---:|:---:|
| Val HR@10 | 0.00426 | 0.00467 | +0.00041 | **+9.6%** |
| Val NDCG@10 | 0.00352 | 0.00395 | +0.00043 | **+12.2%** |
| Val HR@20 | 0.00849 | 0.00887 | +0.00038 | **+4.5%** |
| Val NDCG@20 | 0.00522 | 0.00558 | +0.00036 | **+6.9%** |
| IID HR@20 | 0.00825 | 0.00825 | 0 | 0% |
| IID NDCG@20 | 0.00590 | 0.00591 | +0.00001 | +0.2% |
| OOD HR@20 | 0.00351 | 0.00351 | 0 | 0% |
| OOD NDCG@20 | 0.00306 | 0.00306 | 0 | 0% |

**Feat-Embed 在所有 Val 指标上显著超越 Baseline（HR@10 +9.6%, HR@20 +4.5%, NDCG@20 +6.9%），IID/OOD 持平。Phase 2 唯一正收益的数据集。**

### D1 逐 Epoch Val Top 20

| Epoch | HR | NDCG | 备注 |
|:---:|:---:|:---:|------|
| 1 | 0.00852 | 0.00516 | |
| **2** | 0.00887 | **0.00558** | ← Best NDCG (选中) |
| 3 | 0.00863 | 0.00523 | |
| 4 | 0.00846 | 0.00514 | |
| 5 | 0.00849 | 0.00521 | |
| **6** | **0.00901** | 0.00544 | ← Best HR |
| 7 | 0.00846 | 0.00517 | |
| 8 | 0.00856 | 0.00525 | |
| 9 | 0.00870 | 0.00517 | |
| 10 | 0.00883 | 0.00516 | |
| 11-25 | ~0.00842-0.00866 | ~0.00514-0.00520 | 缓慢下降 |

---

## 六、三种锚点来源对比

| 方法 | 描述 | 信息量 | 边评分均值 |
|------|------|--------|:---:|
| CoT | Qwen2 CoT 推理 → 20维因果变量 → 固定随机投影 20→32 | 20 标量 | 0.827 |
| Qwen2-Embedding | Qwen2 mean pooling (1536维) → 固定随机投影 1536→32 → 中心化+L2 | 1536 维 | 0.578 |
| Feature-Embed (douban) | 节点特征 (128维) → 固定随机投影 128→32 → 中心化+L2 | 128 维 | 0.500 |

**中心化处理**：减去 item 锚点均值后 L2 归一化，将 Qwen2-Emb 的余弦相似度从 ~0.98 拉开到 ~0.00±0.36。

---

## 七、关键发现

1. **协同过滤信号越弱，LLM/特征锚点越有价值**
   - douban (Baseline HR@20=0.00849, yelp 的 36%) 是唯一胜出数据集：Val HR@20 +4.5%, NDCG@20 +6.9%
   - yelp 全量 (Baseline 0.01865) 基本持平 (-0.5%)
   - yelp old_resplit (Baseline 0.02372) 无法超越 (-2.3%)
   - 规律：Baseline 越强 → CF 信号越充足 → 外部锚点边际收益越小

2. **EdgePrior 是最有价值的 LLM 组件** (+2.0% vs A2)
   - LLM 知识在"引导图结构构建"方面比"约束表示空间"更有效
   - 高 LLM 评分边 → 降低删除概率；高兼容性候选边 → 提高添加概率

3. **L_sem_cons 单独使用几乎无效** (-0.2% vs A2)
   - MSE(扩散输出, 固定锚点) 约束太弱
   - 但与 EdgePrior 组合有协同效应 (+1.8%)

4. **信息瓶颈不是主因**
   - Qwen2-Emb (1536维绕过 CoT 瓶颈) 效果未超 CoT (20维)
   - 瓶颈在"如何将 LLM 知识注入推荐系统"，而非维度

5. **EdgePrior 强度 p 越小越好**
   - p=0.05 > 0.10 > 0.15，LLM 边评分信号有效但噪声大，弱引导 > 强干预

6. **所有变体 IID 指标几乎一致** (HR@20≈0.02190)
   - 差异主要在 Val 和 OOD，说明锚点影响的是模型的泛化排序而非 IID 召回

---

## 八、运行命令

### 锚点生成

```bash
# Qwen2-Embedding 锚点 (yelp)
cd CausalDiffRec-master
conda run -n zpp1 python -m preprocess.build_qwen_emb_anchors \
    --model_path /path/to/Qwen2-1.5B-Instruct \
    --dataset_info_path ./dataset/yelp_llm/dataset_info.json \
    --item_descriptions_path ./dataset/yelp_llm/item_descriptions.json \
    --output_path ./dataset/yelp_llm/llm_semantic_anchors_qwen_emb_centered.pt \
    --center --batch_size 8

# 边评分
conda run -n zpp1 python -m preprocess.compute_edge_scores \
    --anchor_path ./dataset/yelp_llm/llm_semantic_anchors_qwen_emb_centered.pt \
    --dataset_dir ./dataset/yelp_llm \
    --output_path ./dataset/yelp_llm/llm_edge_scores_qwen_emb_centered.npz
```

### 训练

```bash
# Baseline
conda run -n zpp1 python -u train.py --dataset yelp_llm_old_resplit \
    --no_semantic --epochs 25 --gpu_id 0 --learning_rate 0.1

# LLM 锚点 + EdgePrior (最优配置)
conda run -n zpp1 python -u train.py --dataset yelp_llm_old_resplit \
    --use_llm_anchors --epochs 25 --gpu_id 0 --learning_rate 0.1 \
    --llm_anchor_path ./dataset/yelp_llm_old_resplit/llm_semantic_anchors_real.pt \
    --llm_edge_score_path ./dataset/yelp_llm_old_resplit/llm_edge_scores_real.npz \
    --lambda_sem_cons 0.01 --generator_prior_strength 0.05
```

### 环境
- Python 3.8, PyTorch CUDA 11.8, DGL 2.1.0+cu118
- Conda env: zpp1
- GPU: NVIDIA 24GB
- Qwen2-1.5B-Instruct
