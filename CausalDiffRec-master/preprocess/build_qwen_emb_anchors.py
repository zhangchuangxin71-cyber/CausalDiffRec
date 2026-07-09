#!/usr/bin/env python
"""
Build anchors directly from Qwen2 embeddings (bypassing CoT bottleneck).

Instead of: CoT → 20 canonical dims → FrozenRandomProjection → 32 dim
This does:  item_description → Qwen2 last_hidden → mean_pool → 32 dim

Advantages:
- No information bottleneck (1536 dim hidden state preserved)
- Batch encoding: all items in one pass (~1-2 min)
- True LLM semantic understanding in the anchors
- All items get unique, LLM-derived anchors

Output: llm_semantic_anchors_qwen_emb.pt [N, anchor_dim]
"""

import json
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import numpy as np


def load_qwen_model(model_path, device='cuda'):
    """Load Qwen2 model for embedding extraction."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map='auto'
    )
    model.eval()
    return tokenizer, model


def encode_texts(texts, tokenizer, model, device='cuda', batch_size=256, max_length=256):
    """Encode texts to embedding vectors via Qwen2 mean pooling."""
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc='Encoding texts'):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(
            batch, return_tensors='pt', padding=True,
            truncation=True, max_length=max_length
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            # Mean pooling over sequence (excluding padding)
            hidden = outputs.hidden_states[-1]  # [B, seq_len, hidden_dim]
            attention_mask = inputs['attention_mask'].unsqueeze(-1).float()
            masked_hidden = hidden * attention_mask
            pooled = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1e-8)
            all_embeddings.append(pooled.cpu())

    return torch.cat(all_embeddings, dim=0)


def build_all_anchors(item_embeddings, user_to_items, num_users, num_items, output_dim=32, seed=42):
    """
    Build [num_users + num_items, output_dim] anchors from Qwen2 embeddings.

    Items: Qwen2_embedding → FixedRandomProjection → L2 normalize
    Users: mean of interacted item anchors → L2 normalize
    """
    input_dim = item_embeddings.shape[1]
    print(f"Item embeddings: {item_embeddings.shape}, projecting {input_dim} → {output_dim}")

    # Fixed random projection (no learning)
    rng = np.random.RandomState(seed)
    W = rng.randn(input_dim, output_dim).astype(np.float32) / np.sqrt(input_dim)

    # Project item embeddings
    item_anchors_np = item_embeddings.numpy() @ W  # [num_items, output_dim]
    item_anchors = F.normalize(torch.tensor(item_anchors_np), p=2, dim=-1)

    # Build user anchors
    user_anchors = torch.zeros(num_users, output_dim)
    for user_idx in range(num_users):
        items = user_to_items.get(user_idx, [])
        valid = [i - num_users for i in items if 0 <= i - num_users < num_items]
        if valid:
            user_anchors[user_idx] = item_anchors[valid].mean(dim=0)

    user_anchors = F.normalize(user_anchors, p=2, dim=-1)
    all_anchors = torch.cat([user_anchors, item_anchors], dim=0)

    print(f"Built anchors: {all_anchors.shape}, "
          f"user norm={user_anchors.norm(dim=-1).mean():.3f}, "
          f"item norm={item_anchors.norm(dim=-1).mean():.3f}")

    return all_anchors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str,
                        default='/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/Qwen2-1.5B-Instruct')
    parser.add_argument('--descriptions_path', type=str, required=True)
    parser.add_argument('--dataset_info_path', type=str, required=True)
    parser.add_argument('--train_graph_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--anchor_dim', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    # Load item descriptions
    with open(args.descriptions_path) as f:
        descriptions = json.load(f)
    num_items = max(int(k) for k in descriptions.keys()) + 1
    print(f"Loaded {len(descriptions)} item descriptions (max_idx={num_items - 1})")

    # Load dataset info
    with open(args.dataset_info_path) as f:
        info = json.load(f)
    num_users = info['num_users']

    # Prepare texts in order of item index
    texts = []
    for i in range(num_items):
        texts.append(descriptions.get(str(i), f"Name: Business_{i} | Categories: Restaurant"))

    # Load Qwen2 model
    print(f"Loading Qwen2 from {args.model_path}...")
    tokenizer, model = load_qwen_model(args.model_path, args.device)

    # Encode all items
    print(f"Encoding {len(texts)} items...")
    item_embeddings = encode_texts(texts, tokenizer, model, args.device, args.batch_size)
    print(f"Raw embeddings: {item_embeddings.shape}")

    # Load train graph for user-item mapping
    import dgl
    train_g = dgl.load_graphs(args.train_graph_path)[0][0]
    train_src = train_g.edges()[0].tolist()
    train_dst = train_g.edges()[1].tolist()
    user_to_items = {}
    for u, i in zip(train_src, train_dst):
        user_to_items.setdefault(int(u), []).append(int(i))

    # Build anchors
    anchors = build_all_anchors(item_embeddings, user_to_items, num_users, num_items,
                                output_dim=args.anchor_dim, seed=args.seed)

    torch.save(anchors, args.output_path)
    print(f"Saved anchors ({anchors.shape}) to {args.output_path}")


if __name__ == '__main__':
    main()
