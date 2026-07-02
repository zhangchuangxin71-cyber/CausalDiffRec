"""
LLM-based text feature extraction for items and users.
Uses Qwen2-1.5B-Instruct (mean pooling of last hidden states) to encode text descriptions.

Output: item_embeddings [num_items, 1536] and optionally user_embeddings [num_users, 1536].
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import argparse
import os


def load_qwen_model(model_path, device='cuda'):
    """Load Qwen2 model for text embedding (mean pooling)."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.float16)
    except TypeError:
        model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        model = model.half()
    model = model.to(device)
    model.eval()
    return tokenizer, model


def encode_texts(texts, tokenizer, model, device='cuda', batch_size=64, max_length=256):
    """
    Encode a list of text strings into embeddings using mean pooling.

    Args:
        texts: list of strings
        tokenizer: Qwen2 tokenizer
        model: Qwen2 model
        device: 'cuda' or 'cpu'
        batch_size: batch size for encoding
        max_length: max token length per text

    Returns:
        embeddings: [N, hidden_dim] tensor
    """
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc='LLM encoding'):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True,
                           max_length=max_length, return_tensors='pt').to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            hidden = outputs.last_hidden_state  # [B, L, D]
            mask = inputs['attention_mask'].unsqueeze(-1).float()
            embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # [B, D]

        all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


def project_embeddings(embeddings, target_dim, use_pca=True, random_state=42):
    """
    Project high-dim embeddings to target dimension.

    Args:
        embeddings: [N, D] tensor
        target_dim: int, target dimension (e.g., 64)
        use_pca: if True, use PCA; if False, use random projection (faster)

    Returns:
        projected: [N, target_dim] tensor
    """
    from sklearn.decomposition import PCA
    from sklearn.random_projection import GaussianRandomProjection

    emb_np = embeddings.numpy()
    if use_pca:
        reducer = PCA(n_components=target_dim, random_state=random_state)
    else:
        reducer = GaussianRandomProjection(n_components=target_dim, random_state=random_state)

    projected = reducer.fit_transform(emb_np)
    projected_tensor = torch.tensor(projected, dtype=torch.float32)

    # L2 normalize
    projected_tensor = torch.nn.functional.normalize(projected_tensor, p=2, dim=-1)

    return projected_tensor


def build_item_text(business_info):
    """
    Build descriptive text for a Yelp business item.
    business_info: dict with keys: name, categories, city, state, stars, review_count
    """
    parts = []
    if business_info.get('name'):
        parts.append(f"Business: {business_info['name']}")
    if business_info.get('categories'):
        cats = business_info['categories'] if isinstance(business_info['categories'], str) else \
               ', '.join(business_info['categories'])
        parts.append(f"Categories: {cats}")
    if business_info.get('city'):
        parts.append(f"City: {business_info['city']}")
    if business_info.get('state'):
        parts.append(f"State: {business_info['state']}")
    if business_info.get('stars'):
        parts.append(f"Rating: {business_info['stars']}/5 stars, {business_info.get('review_count', 0)} reviews")

    return ' | '.join(parts) if parts else 'Unknown business'


def build_user_text(user_info):
    """
    Build descriptive text for a Yelp user.
    user_info: dict with keys: name, review_count, average_stars, yelping_since
    """
    parts = []
    if user_info.get('name'):
        parts.append(f"User: {user_info['name']}")
    if user_info.get('review_count'):
        parts.append(f"Reviews: {user_info['review_count']}")
    if user_info.get('average_stars'):
        parts.append(f"Avg rating: {user_info['average_stars']}")
    if user_info.get('yelping_since'):
        parts.append(f"Member since: {user_info['yelping_since']}")

    return ' | '.join(parts) if parts else 'Unknown user'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str,
                        default='/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/Qwen2-1.5B-Instruct')
    parser.add_argument('--target_dim', type=int, default=64, help='Output dimension after projection')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_text_length', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print(f"Loading Qwen2 model from {args.model_path}...")
    tokenizer, model = load_qwen_model(args.model_path, args.device)
    print("Model loaded.")

    # Test with sample texts
    test_texts = [
        build_item_text({'name': "Joe's Pizza", 'categories': 'Italian, Pizza, Restaurant',
                         'city': 'New York', 'state': 'NY', 'stars': 4.5, 'review_count': 200}),
        build_item_text({'name': "Starbucks", 'categories': 'Coffee & Tea, Food',
                         'city': 'Seattle', 'state': 'WA', 'stars': 3.5, 'review_count': 500}),
    ]
    print(f"Test texts:\n  {test_texts[0]}\n  {test_texts[1]}")
    embs = encode_texts(test_texts, tokenizer, model, args.device, batch_size=2)
    print(f"Raw embedding shape: {embs.shape}")

    if args.target_dim > 0 and args.target_dim < embs.shape[-1]:
        projected = project_embeddings(embs, args.target_dim, use_pca=True)
        print(f"Projected shape: {projected.shape}")
