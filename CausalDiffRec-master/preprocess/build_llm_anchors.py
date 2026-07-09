"""
Build fixed LLM semantic anchors from causal reasoning output.

Takes the structured causal attributes extracted by llm_causal_reasoning.py
and encodes them into fixed embedding vectors that serve as semantic anchors
during training. The encoding is deterministic (frozen random projection),
ensuring anchors are purely LLM-derived, not learned.

Pipeline:
  1. Map free-text causal attributes to canonical dimensions (20-d)
  2. Frozen random projection: 20-d -> 64-d -> 32-d
  3. L2 normalize
  4. User anchors = weighted mean of interacted item anchors
  5. Save to llm_semantic_anchors.pt
"""

import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


# Canonical causal dimensions for the restaurant/service domain
# These form a standardized taxonomy that free-text LLM attributes
# are mapped into. The 20 dimensions cover the main causal factors
# in Yelp user decision-making.
CANONICAL_DIMENSIONS = [
    "food_quality",
    "service_quality",
    "atmosphere",
    "price_value",
    "authenticity",
    "cleanliness",
    "location_convenience",
    "wait_time",
    "portion_size",
    "menu_variety",
    "dietary_options",
    "noise_level",
    "parking",
    "family_friendly",
    "romantic_ambiance",
    "trendy_factor",
    "staff_friendliness",
    "consistency",
    "speed_of_service",
    "overall_experience",
]

# Mapping from free-text attribute names (lowercase) to canonical dimensions
ATTR_TO_CANONICAL = {
    # Food-related
    "food quality": "food_quality",
    "food": "food_quality",
    "taste": "food_quality",
    "flavor": "food_quality",
    "food taste": "food_quality",
    "food flavor": "food_quality",
    "ingredient quality": "food_quality",
    "ingredients": "food_quality",
    "freshness": "food_quality",
    "fresh": "food_quality",
    "dish quality": "food_quality",
    "cuisine quality": "food_quality",
    "pizza quality": "food_quality",
    "sushi quality": "food_quality",
    "coffee quality": "food_quality",
    "drink quality": "food_quality",
    "beverage quality": "food_quality",
    "cocktail quality": "food_quality",
    "beer selection": "menu_variety",
    "wine list": "menu_variety",
    "pastry quality": "food_quality",
    "bread quality": "food_quality",
    "sauce": "food_quality",
    "crust quality": "food_quality",
    "toppings": "food_quality",
    "steak quality": "food_quality",
    "seafood quality": "food_quality",
    "bbq quality": "food_quality",

    # Service-related
    "service": "service_quality",
    "service quality": "service_quality",
    "customer service": "service_quality",
    "service speed": "speed_of_service",
    "speed": "speed_of_service",
    "fast": "speed_of_service",
    "quick": "speed_of_service",
    "slow": "speed_of_service",
    "wait": "wait_time",
    "wait time": "wait_time",
    "wait staff": "service_quality",
    "server": "service_quality",
    "staff": "staff_friendliness",
    "staff friendliness": "staff_friendliness",
    "friendly": "staff_friendliness",
    "attentive": "service_quality",
    "professionalism": "service_quality",
    "professional": "service_quality",
    "knowledgeable": "service_quality",
    "communication": "service_quality",

    # Atmosphere
    "atmosphere": "atmosphere",
    "ambiance": "atmosphere",
    "ambience": "atmosphere",
    "vibe": "atmosphere",
    "decor": "atmosphere",
    "interior": "atmosphere",
    "decor": "atmosphere",
    "setting": "atmosphere",
    "environment": "atmosphere",
    "lighting": "atmosphere",
    "music": "atmosphere",

    # Price
    "price": "price_value",
    "price value": "price_value",
    "value": "price_value",
    "value for money": "price_value",
    "affordable": "price_value",
    "expensive": "price_value",
    "cheap": "price_value",
    "cost": "price_value",
    "prices": "price_value",
    "overpriced": "price_value",
    "worth it": "price_value",
    "bang for buck": "price_value",

    # Authenticity
    "authenticity": "authenticity",
    "authentic": "authenticity",
    "traditional": "authenticity",
    "genuine": "authenticity",
    "real": "authenticity",

    # Cleanliness
    "cleanliness": "cleanliness",
    "clean": "cleanliness",
    "hygiene": "cleanliness",
    "dirty": "cleanliness",

    # Location
    "location": "location_convenience",
    "convenient": "location_convenience",
    "location convenience": "location_convenience",
    "accessible": "location_convenience",

    # Portion
    "portion": "portion_size",
    "portion size": "portion_size",
    "portions": "portion_size",
    "large portions": "portion_size",
    "small portions": "portion_size",
    "serving size": "portion_size",

    # Menu
    "menu": "menu_variety",
    "menu variety": "menu_variety",
    "variety": "menu_variety",
    "options": "menu_variety",
    "selection": "menu_variety",
    "choices": "menu_variety",
    "diverse": "menu_variety",

    # Dietary
    "dietary": "dietary_options",
    "dietary options": "dietary_options",
    "vegetarian": "dietary_options",
    "vegan": "dietary_options",
    "gluten free": "dietary_options",
    "allergies": "dietary_options",

    # Noise
    "noise": "noise_level",
    "noise level": "noise_level",
    "loud": "noise_level",
    "quiet": "noise_level",
    "noisy": "noise_level",

    # Parking
    "parking": "parking",
    "parking availability": "parking",
    "park": "parking",
    "garage": "parking",
    "street parking": "parking",

    # Family
    "family": "family_friendly",
    "family friendly": "family_friendly",
    "kids": "family_friendly",
    "child": "family_friendly",
    "children": "family_friendly",

    # Romantic
    "romantic": "romantic_ambiance",
    "romantic ambiance": "romantic_ambiance",
    "date": "romantic_ambiance",
    "date night": "romantic_ambiance",
    "intimate": "romantic_ambiance",

    # Trendy
    "trendy": "trendy_factor",
    "hip": "trendy_factor",
    "cool": "trendy_factor",
    "modern": "trendy_factor",
    "trending": "trendy_factor",
    "popular": "trendy_factor",

    # Consistency
    "consistency": "consistency",
    "consistent": "consistency",
    "reliable": "consistency",
    "dependable": "consistency",

    # Overall
    "overall": "overall_experience",
    "overall experience": "overall_experience",
    "overall quality": "overall_experience",
    "general": "overall_experience",
    "general quality": "overall_experience",
    "experience": "overall_experience",
    "recommend": "overall_experience",
    "rating": "overall_experience",
}


def map_attribute_to_canonical(attr_name, default=None):
    """
    Map a free-text attribute name to a canonical dimension.
    Uses substring matching against ATTR_TO_CANONICAL.
    """
    attr_lower = attr_name.lower().strip().replace('-', ' ').replace('_', ' ')

    # Exact match
    if attr_lower in ATTR_TO_CANONICAL:
        return ATTR_TO_CANONICAL[attr_lower]

    # Substring match (longest first to avoid partial matches)
    for key in sorted(ATTR_TO_CANONICAL, key=len, reverse=True):
        if key in attr_lower or attr_lower in key:
            return ATTR_TO_CANONICAL[key]

    return default


def build_canonical_vector(causal_attrs, dims=CANONICAL_DIMENSIONS):
    """
    Map a dict of {attr_name: score} to canonical dimension vector.

    When multiple free-text attributes map to the same canonical dim,
    their scores are averaged.
    """
    dim_values = {d: [] for d in dims}

    for attr, score in causal_attrs.items():
        if not isinstance(score, (int, float)):
            continue
        canonical = map_attribute_to_canonical(attr)
        if canonical:
            dim_values[canonical].append(score)

    vec = np.zeros(len(dims), dtype=np.float32)
    for i, dim in enumerate(dims):
        vals = dim_values[dim]
        if vals:
            vec[i] = np.mean(vals)

    return vec


class FrozenRandomProjection:
    """
    Deterministic projection from canonical dim space to anchor space.
    Uses a fixed random matrix (seeded) -> frozen, no learning involved.

    Architecture: canonical_dim -> 2*canonical_dim -> output_dim
    All weights are randomly initialized with fixed seed and never updated.
    """

    def __init__(self, input_dim, hidden_multiplier=2, output_dim=32, seed=42):
        rng = np.random.RandomState(seed)

        # Layer 1: input -> hidden (with nonlinearity)
        hidden_dim = input_dim * hidden_multiplier
        self.W1 = rng.randn(input_dim, hidden_dim).astype(np.float32) / np.sqrt(input_dim)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)

        # Layer 2: hidden -> output
        self.W2 = rng.randn(hidden_dim, output_dim).astype(np.float32) / np.sqrt(hidden_dim)
        self.b2 = np.zeros(output_dim, dtype=np.float32)

    def project(self, x):
        """x: [..., input_dim] -> [..., output_dim] (L2 normalized)"""
        h = np.tanh(x @ self.W1 + self.b1)
        out = h @ self.W2 + self.b2
        # L2 normalize
        norm = np.linalg.norm(out, axis=-1, keepdims=True)
        norm = np.maximum(norm, 1e-8)
        return out / norm


def build_all_anchors(item_causal_attrs, user_to_items, num_users, num_items,
                       output_dim=32, seed=42):
    """
    Build [num_users + num_items, output_dim] semantic anchor matrix.

    Items: map causal_attrs -> canonical vector -> frozen projection -> anchor
    Users: anchor = mean of interacted item anchors (then re-normalized)
    """
    n_canonical = len(CANONICAL_DIMENSIONS)
    projection = FrozenRandomProjection(
        input_dim=n_canonical, output_dim=output_dim, seed=seed
    )

    total_nodes = num_users + num_items
    item_offset = num_users

    # Build item anchors
    item_canonical = np.zeros((num_items, n_canonical), dtype=np.float32)
    item_count = 0
    fallback_count = 0

    for item_idx in range(num_items):
        key = str(item_idx)
        if key in item_causal_attrs:
            attrs = item_causal_attrs[key].get('causal_attributes', {})
            item_canonical[item_idx] = build_canonical_vector(attrs)
            if item_causal_attrs[key].get('_fallback'):
                fallback_count += 1
        else:
            # No causal attrs -> zero vector
            pass
        item_count += 1

    # Project items
    item_anchors_np = projection.project(item_canonical)  # [num_items, output_dim]
    item_anchors = torch.tensor(item_anchors_np, dtype=torch.float32)

    # Build user anchors as mean of interacted item anchors
    user_anchors = torch.zeros(num_users, output_dim)
    for user_idx in range(num_users):
        items = user_to_items.get(user_idx, [])
        valid_items = [i - num_users for i in items
                       if 0 <= i - num_users < num_items]
        if valid_items:
            user_anchors[user_idx] = item_anchors[valid_items].mean(dim=0)

    # L2 normalize user anchors
    user_anchors = F.normalize(user_anchors, p=2, dim=-1)

    # Combine
    all_anchors = torch.cat([user_anchors, item_anchors], dim=0)
    all_anchors = F.normalize(all_anchors, p=2, dim=-1)

    print(f"Built anchors: {all_anchors.shape}, "
          f"user mean norm={user_anchors.norm(dim=-1).mean():.3f}, "
          f"item mean norm={item_anchors.norm(dim=-1).mean():.3f}, "
          f"fallback rate={fallback_count}/{item_count} ({100*fallback_count/max(1,item_count):.1f}%)")

    return all_anchors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build fixed LLM semantic anchors')
    parser.add_argument('--causal_attrs_path', type=str,
                        default='./dataset/yelp_llm/llm_causal_attrs.json')
    parser.add_argument('--dataset_info_path', type=str,
                        default='./dataset/yelp_llm/dataset_info.json')
    parser.add_argument('--train_graph_path', type=str,
                        default='./dataset/yelp_llm/yelp_llm_train.bin')
    parser.add_argument('--output_path', type=str,
                        default='./dataset/yelp_llm/llm_semantic_anchors.pt')
    parser.add_argument('--anchor_dim', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Load causal attributes
    print(f"Loading causal attributes from {args.causal_attrs_path}...")
    with open(args.causal_attrs_path, 'r') as f:
        item_causal_attrs = json.load(f)
    print(f"Loaded attrs for {len(item_causal_attrs)} items")

    # Load dataset info
    with open(args.dataset_info_path, 'r') as f:
        info = json.load(f)
    num_users = info['num_users']
    num_items = info['num_items']
    print(f"Dataset: {num_users} users, {num_items} items")

    # Load training graph to get user-item interactions for user anchor building
    import dgl
    print(f"Loading train graph from {args.train_graph_path}...")
    train_g = dgl.load_graphs(args.train_graph_path)[0][0]
    train_src = train_g.edges()[0].tolist()
    train_dst = train_g.edges()[1].tolist()

    user_to_items = {}
    for u, i in zip(train_src, train_dst):
        u_i = int(u)
        i_i = int(i)
        if u_i not in user_to_items:
            user_to_items[u_i] = []
        user_to_items[u_i].append(i_i)

    # Build anchors
    anchors = build_all_anchors(
        item_causal_attrs, user_to_items,
        num_users, num_items,
        output_dim=args.anchor_dim, seed=args.seed
    )

    # Save
    torch.save(anchors, args.output_path)
    print(f"Saved semantic anchors ({anchors.shape}) to {args.output_path}")
