# CausalDiffRec Phase 2 研究内容详解

## 面向PPT汇报的完整流程与原理细节

---

## 一、研究背景与核心问题

### 1.1 推荐系统的根本挑战

推荐系统的核心任务是预测用户对物品的偏好。传统方法（协同过滤、LightGCN等）直接从历史交互中学习用户和物品的embedding表示，但存在一个根本性问题：**历史交互数据中存在混淆因子（Confounders）**。

例如，用户购买某商品可能不是因为真正喜欢，而是因为：
- **流行度偏差（Popularity Bias）**：热门商品曝光率高，用户被动消费
- **位置偏差**：商品排在列表前面所以被点击
- **社交影响**：朋友推荐而非真实偏好

这些混淆因子导致模型学到的是**虚假关联（Spurious Correlations）**，而非真实的因果偏好关系。在分布外（OOD）场景下（如向用户推荐非热门商品），模型性能急剧下降。

### 1.2 因果推理的解决思路

核心思想来自因果科学中的**do-calculus**：如果我们能切断混淆因子对用户偏好的影响路径，就能还原出用户对物品的真实偏好。

数学上，目标是从观测数据 $P(Y|U,I)$ 中恢复干预分布 $P(Y|do(U,I))$。这需要：
1. 识别并分离混淆因子的影响
2. 建模环境变量（Environment）来表示不同的混淆偏差
3. 学习在多个环境下保持不变的**因果不变表示（Causal Invariant Representation）**

### 1.3 Phase 1 的局限性

Phase 1 使用GCN从图结构中**自学习**语义锚点，存在本质缺陷：
- GCN的输出依赖于训练图结构本身，无法区分因果信号和混淆信号
- 语义锚点的质量受限于观测数据，形成"自己监督自己"的循环
- 无法注入外部先验知识

### 1.4 Phase 2 的核心创新

**使用大语言模型（LLM）的因果推理能力作为外部知识源**，生成有因果含义的语义锚点，替代自学习的GCN锚点。

核心假设：LLM通过Chain-of-Thought推理，能够识别物品属性中哪些是"导致用户喜欢的因果因素"（如食物质量、服务态度），哪些是"混淆因素"（如流行度、地理位置），从而为每个物品生成有信息量的因果特征向量。

---

## 二、整体框架：CausalDiffRec 四层架构

CausalDiffRec由四个核心模块构成，形成完整的因果推荐管线：

```
用户-物品交互图 (二部图)
        │
        ▼
┌──────────────────────────────────────┐
│  第一层: Graph Editor (环境生成器)     │
│  生成 K 个不同偏好的图环境              │
│  低秩策略: B_k = U_k @ V_k^T           │
└──────────────────────────────────────┘
        │  K个扰动图
        ▼
┌──────────────────────────────────────┐
│  第二层: VGAE 编码器                   │
│  将每个环境的图编码为节点隐表示 z        │
│  1层GCN → μ, σ → 重参数化 → z          │
└──────────────────────────────────────┐
        │  z (每个环境)
        ▼
┌──────────────────────────────────────┐
│  第三层: 扩散模型 (Diffusion)          │
│  对隐变量加噪→去噪，学习不变表示         │
│  条件: [环境推断嵌入 || 语义锚点]        │
└──────────────────────────────────────┐
        │  E_inv (因果不变表示)
        ▼
┌──────────────────────────────────────┐
│  第四层: LightGCN 推荐层               │
│  BPR损失 + L2正则 → 最终推荐分数        │
└──────────────────────────────────────┘
```

### 2.1 第一层：Graph Editor（多环境图生成器）

**设计动机**：因果不变学习需要多个"环境"（不同混淆偏差下的数据分布），模拟用户在不同曝光偏差下的交互模式。

**技术实现**：
- 维护 $K$ 个低秩矩阵对 $(U_k, V_k)$，每个形状为 $(N, r)$，其中 $r=64$ 为秩
- 策略矩阵：$P_k = \text{softmax}(U_k @ V_k^T)$，形状 $(N, N)$，表示节点间边的概率
- 对每个环境 $k$：
  1. 从原始图中以 $p=0.8$ 的概率随机丢弃边（模拟曝光偏差变化）
  2. 从策略矩阵采样 $M$ 条边进行toggle（添加/删除）
  3. 输出扰动后的边索引

**LLM引导增强（Phase 2新增）**：
- 弃边时：LLM高分的边降低丢弃概率（优先保留因果边）
- 加边时：从LLM高分的候选(user, item)对中采样添加
- 损失包含 EdgePriorLoss：惩罚丢弃高LLM分边的行为

**关键公式**：
```
drop_prob = noise_level × (1 - prior_strength × llm_score)
keep_prob = 1 - drop_prob (clamped to [0, 1])
```

### 2.2 第二层：VGAE 编码器

**功能**：将扰动后的图结构编码为节点隐表示。

**结构**：
- 1层GCN（输入维度 → hidden1=8 → hidden2=8）
- 输出每个节点的8维隐向量 $z_i$

**为什么用VGAE**：图自编码器能捕捉图的结构信息，而变分版本提供了良好的隐空间正则化。

### 2.3 第三层：扩散模型（核心创新模块）

这是整个框架最核心的模块。扩散模型的作用是：**从被环境混淆的隐表示中，恢复出因果不变的用户/物品表示**。

**前向过程（加噪）**：
- 从VGAE编码的 $z_0$ 出发，逐步添加高斯噪声
- $q(z_t | z_{t-1}) = \mathcal{N}(z_t; \sqrt{1-\beta_t} z_{t-1}, \beta_t \mathbf{I})$
- 共 $T=100$ 步，噪声调度从 $\beta_{min}=0.001$ 到 $\beta_{max}=0.009$

**反向过程（去噪/生成）**：
- 训练一个MLP（DNN）来预测 $z_0$（即 $x_0$-prediction）
- 关键：MLP以 **[环境推断嵌入 || 语义锚点]** 为条件进行去噪
- $\hat{z}_0 = \text{DNN}(z_t, t, [\text{env\_emb} \oplus \text{sem\_anchor}])$

**条件向量的构成**：
1. **环境推断嵌入（env_emb）**：由EVAE从VGAE隐变量 $z$ 中推断，捕捉当前环境的偏差特征，维度=8
2. **语义锚点（sem_anchor）**：LLM生成的因果知识向量，维度=原始语义维度，投影到8维

条件向量的总维度=16（8+8），告诉扩散模型：
- "当前处于什么环境偏差下" （环境嵌入）
- "真正的因果特征应该是什么方向" （语义锚点）

### 2.4 第四层：LightGCN 推荐层

**功能**：将扩散模型输出的因果不变表示转化为最终的推荐分数。

**流程**：
1. 使用训练好的模型生成所有节点的最终embedding（去噪后的 $E_{inv}$）
2. 构建用户-物品交互矩阵的归一化拉普拉斯矩阵
3. 3层LightGCN传播：$E^{(l+1)} = \tilde{A} E^{(l)}$
4. 最终表示：$E_{final} = \text{mean}(E^{(0)}, E^{(1)}, E^{(2)}, E^{(3)})$
5. 推荐分数：$\text{score}(u,i) = e_u^T e_i$

**训练损失**：
- BPR损失：$\mathcal{L}_{BPR} = -\log \sigma(s(u,i^+) - s(u,i^-))$
- L2正则：$10^{-3} \times \|e\|_2^2$

---

## 三、Phase 2 核心模块详解：LLM因果锚点管线

整个Phase 2的**数据准备管线**是本次实验的核心创新，分为4个步骤：

### 3.1 Step 1: 差异化物品描述生成 (gen_item_descriptions.py)

**问题**：之前的实验中，所有物品使用模板化描述，导致即使运行LLM推理，所有物品的因果属性也几乎相同。

**解决方案**：基于 `item_idx % N` 的确定性映射，为每个物品生成差异化的文本描述：

```python
# 25 种真实Yelp类别
categories = [
    "Italian Restaurant, Pizza",
    "Coffee & Tea, Bakeries",
    "Seafood, Steakhouses",
    ...
]

# 15 个美国真实城市
cities = [
    "Philadelphia, PA",
    "Portland, OR",
    "Las Vegas, NV",
    ...
]

# 20个不同评分数和评分数
ratings = [
    "Rating: 4.2/5, 15 reviews",
    "Rating: 3.8/5, 180 reviews",
    ...
]
```

输出示例：
```
Item 0:    Categories: Italian Restaurant, Pizza | Location: Philadelphia, PA | Rating: 4.2/5, 15 reviews | outdoor seating
Item 500:  Categories: Coffee & Tea, Bakeries | Location: Portland, OR | Rating: 3.8/5, 180 reviews | vegetarian options
```

### 3.2 Step 2: Qwen2 CoT 因果推理 (llm_causal_reasoning.py)

这是整个管线中**最关键**的步骤，也是时间消耗最大的步骤。

**模型选择**：Qwen2-1.5B-Instruct
- 1.5B参数，可在单卡消费级GPU运行
- 指令微调版本，擅长遵循推理格式
- 推理温度设为0.3，确保一致性同时保留一定多样性

**CoT Prompt设计**（核心）：

```
System: You are a causal reasoning expert for recommendation systems.
Your task is to identify the causal factors that make users like a business.

For each business, you must:
1. Analyze which attributes CAUSALLY influence user preference (not just correlate)
2. Distinguish causal factors from confounding factors
   - Causal: food quality, service attitude, price-reasonableness → directly causes satisfaction
   - Confounding: popularity, location, number of reviews → correlates but doesn't cause satisfaction
3. Assign an importance score (0-10) for each causal attribute
4. Provide step-by-step reasoning

User: [Item Description]

Output format (JSON):
{
    "causal_attrs": {
        "attr_name": score (0-10),
        ...
    },
    "confounding_attrs": ["list of confounders"],
    "reasoning": "step-by-step reasoning text"
}
```

**CoT推理的关键价值**：
- LLM能够利用其训练中获得的**世界知识**来区分因果与混淆
- 例如：知道"食物质量高→用户满意"是因果链，而"位于市中心→流行"是混淆
- 这种知识是**外部的、先验的**，不依赖于训练数据中的统计相关性

**规模策略**：
- 阶段A（快速验证）：100个物品，~30分钟
- 阶段B（中等规模）：500个物品，~2.5小时
- 阶段C（全量，可选）：9846个物品，~8小时

### 3.3 Step 3: 构建语义锚点 (build_llm_anchors.py)

**目标**：将LLM的文本推理结果转化为可训练使用的数值向量。

**构建流程**：

1. **属性收集**：从所有物品的CoT推理结果中收集所有因果属性名称，构建全局属性词表：
   ```
   {food_quality: 0, service: 1, price: 2, ambiance: 3, ...}
   ```

2. **向量构建**：为每个物品 $i$ 构建初始因果属性向量 $a_i \in \mathbb{R}^D$：
   ```
   a_i[j] = LLM_score(item_i, attr_j) / 10.0  # 归一化到[0,1]
   ```
   - 如果LLM没有提到某属性，该维度为0
   - D = 全局属性词表大小（取决于CoT输出的属性丰富度）

3. **降维与编码**：使用PCA或直接使用原始向量
   - 如果 $D > 32$，用PCA降至32维
   - 每个属性向量 $a_i$ 就是物品 $i$ 的**原始语义锚点**（raw semantic anchor）

4. **L2归一化**：所有锚点向量进行L2归一化
   ```
   anchor_i = a_i / ||a_i||_2
   ```
   确保所有锚点的尺度可比

5. **Fallback机制**：没有CoT输出的物品，使用剩余物品锚点的均值作为fallback

**输出**：`llm_semantic_anchors_real.pt` — 形状为 `[N_items, semantic_dim]` 的tensor

### 3.4 Step 4: 计算边评分矩阵 (compute_edge_scores.py)

**目标**：为每对(user, item)计算LLM引导的可靠性评分，用于指导Graph Editor的边扰动。

**计算方式**：用户 $u$ 和物品 $i$ 之间的边评分：
```
edge_score(u, i) = cosine_similarity(
    mean(anchors[items_liked_by_u]),
    anchors[i]
)
```

即：**用户喜欢的物品的锚点均值** 与 **候选物品锚点** 的余弦相似度。

**直觉**：
- 高相似度 → 用户偏好与该物品的因果特征匹配 → 边更可靠
- 低相似度 → 用户可能因为混淆因素（如流行度）而点击 → 边不可靠

**输出**：`llm_edge_scores_real.npz` — 稀疏CSR矩阵，形状 `[num_users, num_items]`，值域 $[0, 1]$

---

## 四、损失函数设计

CausalDiffRec使用多层次复合损失函数，每个损失项对应一个特定的学习目标。

### 4.1 损失全景图

```
Total Loss = L_causal_invariance      ← 因果不变性（外层）
           + L_diffusion               ← 扩散模型ELBO
           + L_vgae                    ← 图重建质量
           + L_env_inference           ← 环境推断质量
           + λ_sem × L_sem_cons        ← 语义一致性
           + α × L_edge_prior          ← 边先验引导 (Phase 2)
           + L_bpr + L_reg             ← 推荐质量
```

### 4.2 因果不变损失（外层）

这是CausalDiffRec最核心的损失设计，来自**不变风险最小化（IRM）**的思想：

$$\mathcal{L}_{causal} = \text{Var}(\{\mathcal{L}_k\}_{k=1}^K) + \beta(t) \cdot \text{Mean}(\{\mathcal{L}_k\}_{k=1}^K)$$

其中：
- $\mathcal{L}_k$ 是第 $k$ 个环境下的内部损失
- $\text{Var}(\cdot)$ 鼓励不同环境下损失一致 → 学到的是跨环境**不变**的特征
- $\beta(t) = t/T$ 是逐渐增大的权重，训练初期关注不变性，后期关注整体拟合

**直觉**：如果模型学到的表示是真正的因果特征，那么在不同混淆偏差下，推荐性能应该保持稳定。反之，如果学到了混淆特征（如流行度），那么在不同环境下性能差异会很大。

### 4.3 扩散模型损失

标准扩散模型的变分下界（ELBO），采用 $x_0$-prediction：

$$\mathcal{L}_{diff} = \mathbb{E}_{t, z_0, \epsilon} \left[\|z_0 - \hat{z}_0(z_t, t, c)\|^2\right]$$

其中条件 $c = [\text{env\_emb} \oplus \text{sem\_anchor}]$ 是关键——扩散模型在去噪时知道"应该往哪个语义方向恢复"。

`reweight=True` 时为不同时间步分配不同的权重（对高噪声步给予更高权重）。

### 4.4 语义一致性损失（Phase 2 核心新增）

这是Phase 2最重要的新增损失项，分为两个版本：

**旧版本（Phase 1, L_sem_cons）**：
$$\mathcal{L}_{sem\_old} = \text{MSE}(z_{sem}^k, z_{sem}^{baseline})$$
约束GCN在不同扰动图下输出相似的语义锚点（自监督，无外部知识）。

**新版本（Phase 2, L_sem_cons_v2）**：
$$\mathcal{L}_{sem\_v2} = 0.7 \times \underbrace{\text{MSE}(E_{inv}, z_{sem}^{LLM})}_{\text{幅度对齐}} + 0.3 \times \underbrace{(1 - \cos(E_{inv}, z_{sem}^{LLM}))}_{\text{方向对齐}}$$

- **MSE项（70%权重）**：约束扩散输出的幅度与LLM知识一致——保证数值尺度合理
- **余弦距离项（30%权重）**：约束扩散输出的方向与LLM理解的"因果关系"对齐——保证语义正确

**为什么这个设计更好**：
- 旧版是"GCN输出自洽"——循环论证，无外部信息
- 新版是"扩散输出→LLM知识"——将模型输出对齐到真实世界因果关系
- MSE + Cosine的组合同时约束了幅度和方向，比单独使用任一种更全面

### 4.5 边先验损失（Phase 2 新增）

$$\mathcal{L}_{edge\_prior} = -\mathbb{E}_{e \in \text{kept}}\left[(2 \cdot \text{llm\_score}(e) - 1)\right]$$

- LLM高分边被保留 → 正奖励（损失减少）
- LLM低分边被保留 → 惩罚（损失增加）
- LLM高分边被丢弃 → 惩罚

**直觉**：Graph Editor应保留LLM认为"因果合理"的边，丢弃"混淆驱动"的边。

---

## 五、训练流程详解

### 5.1 单Epoch训练循环

```
for epoch in 1..E:
    for each of K environments (k = 0, 1, ..., K-1):
        1. Graph Editor 生成扰动图 G_k
           - 如果启用LLM引导：EdgeScoreProvider 影响弃边/加边概率
        2. VGAE 编码 G_k → 节点隐表示 z_k
        3. EVAE 推断环境嵌入 env_emb_k
        4. 组合条件 c_k = [env_emb_k || sem_anchor_k]
        5. 扩散模型训练：
           - 随机采样时间步 t
           - 前向加噪：z_t = √(ᾱ_t)z_0 + √(1-ᾱ_t)ε
           - 反向预测：ẑ_0 = DNN(z_t, t, c_k)
           - L_diff = ||z_0 - ẑ_0||²
        6. 计算各子损失
    7. 计算因果不变损失 L_causal
    8. 梯度更新（外层模型 + Generator的强化学习式更新）
    9. LightGCN BPR训练
    10. 验证集评估（每val_interval个epoch）
    11. Early stopping检查
```

### 5.2 Generator的特殊训练方式（强化学习）

Graph Editor不通过直接的梯度下降训练（因为边采样操作不可微），而是采用类REINFORCE的方法：

```
L_generator = -reward × log_p(edges) - 0.05 × entropy + 0.1 × edge_prior_loss

其中 reward = Var({L_k})  ← 不同环境间损失的方差
```

- **高方差** → 模型学到的表示对环境敏感（学的是混淆特征）→ Generator得到高reward → 鼓励继续探索不同环境
- **低方差** → 模型已学到不变表示 → Generator的reward降低
- **熵正则**（系数0.05）：防止Generator坍缩为确定性策略
- **边先验损失**（系数0.1）：LLM知识引导

### 5.3 推理阶段（生成最终推荐）

训练完成后，推理使用**融合策略**：

1. 使用原始图（非扰动）通过VGAE编码
2. EVAE推断环境嵌入
3. 扩散模型多步去噪（sampling_steps=100, sampling_noise=False）
4. 多次采样取平均（num_samples=1，可增加）
5. LightGCN传播
6. 内积打分

---

## 六、超参数搜索策略

### 6.1 核心超参数

| 参数 | 含义 | 搜索范围 | 默认值 |
|------|------|---------|--------|
| `lambda_sem_cons` | 语义一致性损失权重 | {0.01, 0.05, 0.1} | 0.1 |
| `generator_prior_strength` | LLM边评分对Generator的影响强度 | {0.1, 0.3} | 0.3 |
| `anchor_proj_dim` | 锚点投影维度 | 8 (固定) | 8 |

### 6.2 搜索方法：顺序贪心搜索

```
Round 1: 固定 prior_strength=0.3, 搜索 lambda ∈ {0.01, 0.05, 0.1}
         选出最佳 lambda*

Round 2: 固定 lambda*, 搜索 prior_strength ∈ {0.1, 0.3}
         选出最佳 (lambda*, prior_strength*)
```

### 6.3 关键洞察：为什么降低约束强度

上次实验的教训是**过早饱和**（Epoch 11-25指标完全冻结），根本原因是：
- `lambda_sem_cons=0.1` 约束过强，模型过早被锁定在固定的语义锚点附近
- `generator_prior_strength=0.3` 限制了Generator的探索能力

本次搜索方向**全面降低约束**：
- `lambda_sem_cons` 从0.1向下搜索到0.01（降低10倍），给扩散模型更多自由度
- `generator_prior_strength` 从0.3向下搜索到0.1，减轻LLM引导，允许Generator更多自主探索

---

## 七、实验对比设计

### 7.1 对比方案矩阵

| 方案 | 锚点来源 | Generator引导 | L_sem_cons | 科学问题 |
|------|---------|-------------|------------|---------|
| **B0** | 无 | 随机 | 无 | 因果模块是否必要？ |
| **P1** | 随机向量 | 无(随机) | v2 | 合成锚点 vs 真实LLM知识？ |
| **P2** | CoT 100 | LLM边评分 | v2 | 少量LLM知识的效果？ |
| **P3** | CoT 100 | LLM边评分(弱) | v2(弱) | 弱约束是否更好？ |
| **P4** | CoT 500 | LLM边评分 | v2 | 更多LLM知识的上限？ |

### 7.2 消融实验设计

| 消融 | 锚点 | 边引导 | L_sem_cons | 验证目标 |
|------|------|--------|------------|---------|
| Full | CoT | ✓ | v2 | 完整方案 |
| No Edge | CoT | ✗ | v2 | 边引导的贡献 |
| No L_sem | CoT | ✓ | ✗ | 一致性损失的贡献 |
| Synthetic | 随机 | ✓ | v2 | 锚点质量的贡献 |

### 7.3 评估指标

- **主要指标**：HR@20, NDCG@20, OOD HR@20
- **次要指标**：Precision@20, Recall@20, 训练损失曲线, 收敛速度
- **成功标准**：
  - 显著成功：IID HR@20 相对Baseline提升 > 5%
  - 边际成功：提升 1-5% 或 OOD HR@20 显著提升

---

## 八、关键风险与缓解策略

| 风险 | 原因 | 缓解措施 |
|------|------|---------|
| CoT输出解析失败 | LLM不遵循JSON格式 | fallback_causal_attrs 使用均值兜底 |
| 100物品锚点不够区分 | 覆盖度不足 | 扩展到500物品 |
| 过早饱和 | 约束过强 | lambda降至0.01 |
| Qwen2 OOM | 1.5B模型显存不足 | 减小max_tokens/batch_size |
| 锚点质量不高 | Qwen2规模有限 | 可升级为更大模型(Qwen2-7B) |

---

## 九、预期贡献与科学意义

1. **首次系统验证LLM因果知识在推荐去偏中的有效性**：将LLM的CoT推理能力引入因果推荐框架，提供外部先验知识

2. **提出"固定LLM锚点 + 扩散模型对齐"的新范式**：取代自监督语义锚点，切断"数据→锚点→数据"的循环论证

3. **解耦语义知识与图结构学习**：LLM提供语义知识（what），扩散模型学习不变表示（how），Graph Editor探索环境（where）

4. **为多模态因果推荐铺路**：如果文本模态的LLM知识有效，图像、评论等多模态LLM知识也可类似引入
