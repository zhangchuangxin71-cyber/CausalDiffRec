# 语义锚点引导因果扩散 - 详细设计方案

## 一、causal_weights 计算方案

### 1.1 核心思想

因果权重衡量**每个节点在不同扰动环境下的表示稳定性**。

- 如果节点 k 的 VGAE 潜在表示 z_k 在不同环境间变化很大 → 该节点对环境敏感（虚假相关）→ 低因果权重
- 如果 z_k 在各环境间保持一致 → 因果关系稳定 → 高因果权重

### 1.2 计算公式

对于 K 个环境，每轮获得 {z_0, z_1, ..., z_{K-1}}：

```
per_node_variance[n] = mean_k(||z_k[n] - z_mean[n]||^2)    # [N]
causal_weight[n] = exp(-per_node_variance[n] / temperature)  # [N], 范围 (0, 1]
```

### 1.3 EMA 机制（解决时序依赖）

causal_weights 需要在 DNN 条件中使用，但又依赖多环境对比结果，存在因果循环。

**方案**: 使用指数移动平均 (EMA)，跨 epoch 维护稳定估计：

```python
# 初始化 (epoch 0)
causal_weights_ema = torch.ones(N)  # 初始假设所有节点因果等价

# 每个 epoch 后更新
new_weights = compute_causal_weights([z_0, z_1])  # 从当前 K 个环境计算
causal_weights_ema = 0.8 * causal_weights_ema + 0.2 * new_weights  # EMA
```

第 1 个 epoch 使用全 1 初始化（无先验），之后每个 epoch 使用上一轮的 EMA 估计。

### 1.4 设计理由

- **温度参数 τ**: 控制权重分布的锐度，默认 τ=1.0
- **EMA 动量 0.8**: 保证稳定性，避免单轮噪声干扰
- **全 1 初始化**: 第 1 轮无偏，让模型先学习基本的 VGAE 表示

---

## 二、SemanticAnchorExtractor 模块

### 2.1 架构设计

```
Input:  feats [N, 16] + causal_weights [N] + edge_index [2, E]
       ↓
       Concat: [N, 17]  (feats + causal_weight as extra feature)
       ↓
       GCNConv(17, 32) → ReLU → Dropout(0.3)
       ↓
       Linear(32, 32) → L2 Normalize
       ↓
Output: z_semantic [N, 32]
```

设计理由：
- **单层 GCN**: 根据实验教训，单层泛化优于多层
- **causal_weight 作为节点特征拼接**: 而非注意力权重，避免与 GCN 的消息传递机制冲突
- **L2 Normalize**: 确保语义锚点尺度稳定，便于后续拼接和一致性约束

### 2.2 维度投影（避免条件信号失衡）

在注入 DNN 前，将 z_semantic [N, 32] 线性投影至 [N, 8]，与 env_embeddings 维度相同：

```python
self.sem_proj = nn.Linear(32, 8)  # 投影层，与 env_size 匹配
z_sem_proj = self.sem_proj(z_semantic)  # [N, 8]
```

这样 DNN 条件输入维度变化：`[x(8) + time_emb(10) + env(8)]` → `[x(8) + time_emb(10) + env(8) + sem(8)]` = 34（从 26 增加 8 维）。

---

## 三、L_sem_cons 语义一致性损失

### 3.1 定义

```
z_sem_baseline = SemanticAnchorExtractor(feats, edge_index_original, causal_weights)
z_sem_perturb  = SemanticAnchorExtractor(feats, dge_index_k, causal_weights)
L_sem_cons = (1/K) * Σ_k MSE(z_sem_perturb_k, z_sem_baseline)
```

### 3.2 设计理由

- **跨环境一致性**: 约束语义锚点在原始图和扰动图下保持一致
- **使用原始边作为 baseline**: 原始边是可信的观测数据，扰动边是生成器产生的反事实环境
- **MSE 而非余弦相似度**: MSE 同时约束方向和幅度，更严格

---

## 四、DNN 修改

### 4.1 参数变更

```python
class DNN(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, env_size, 
                 semantic_dim=0,  # 新增: 语义特征维度, 0 表示不使用
                 time_type="cat", norm=False, act_func='tanh', dropout=0.5):
```

### 4.2 输入维度计算

```python
# 修改前: in_dims_temp = [in_dims[0] + time_emb_dim + env_size] + in_dims[1:]
# 修改后: in_dims_temp = [in_dims[0] + time_emb_dim + env_size + semantic_dim] + in_dims[1:]
```

### 4.3 前向传播

```python
def forward(self, x, timesteps, e, s=None):  # s: 可选的语义锚点
    h = torch.cat([x, emb, e], dim=-1)
    if s is not None:
        h = torch.cat([h, s], dim=-1)  # 拼接语义锚点
    ...
```

使用 `s=None` 默认值保持向后兼容，推理时也可不传语义锚点。

---

## 五、train.py 修改

### 5.1 新增组件

```python
# initialize_models() 中新增
semantic_extractor = SemanticAnchorExtractor(
    in_dim=in_dim, hidden_dim=32, out_dim=32, device=device
).to(device)
sem_proj = nn.Linear(32, args.hidden2).to(device)  # 投影到 env_size
```

### 5.2 run_epoch() 修改

```
伪代码:

# 0. 从 EMA 获取当前 causal_weights (CPU)
causal_weights = causal_weights_ema.to(device)

# 1. 计算 baseline 语义锚点 (原始边)
z_sem_baseline = semantic_extractor(feats, edge_index, causal_weights)

for k in range(K):
    dge_index, log_p, entropy = generator(...)
    
    # 2. 扰动图语义锚点
    z_sem_k = semantic_extractor(feats, dge_index, causal_weights)
    z_sem_proj = sem_proj(z_sem_k)  # [N, 32] → [N, 8]
    
    # 3. VGAE 编码 (保持不变)
    batch_latent = vgae_model.encoder(feats, dge_index)
    
    # 4. 环境推断 (保持不变)
    env_embeddings = env_infer_model.decode(batch_latent)
    
    # 5. 合并条件
    condition = torch.cat([env_embeddings, z_sem_proj], dim=-1)  # [N, 16]
    
    # 6. 扩散训练 (条件注入)
    terms = diffusion_model.training_losses(mlp_model, batch_latent, condition, ...)
    
    # 7. 收集 z_k 用于后续 causal_weights 计算
    z_list.append(batch_latent.detach())
    
    # 8. 累积语义一致性损失
    L_sem_cons += MSE(z_sem_k, z_sem_baseline)

# 9. 总损失
loss = 0.5*(elbo+vgae) + 0.1*infer + lambda_sem * L_sem_cons

# 10. 更新 EMA causal_weights
new_weights = compute_causal_weights(z_list)
causal_weights_ema = 0.8 * causal_weights_ema + 0.2 * new_weights
```

### 5.3 generate_embeddings() 修改

推理时使用原始边的语义锚点：

```python
z_semantic = semantic_extractor(features, edge_index, causal_weights_ema)
z_sem_proj = sem_proj(z_semantic)
condition = torch.cat([env_embeddings, z_sem_proj], dim=-1)
diffused_z = diffusion_model.p_sample(mlp_model, z, condition, ...)
```
