#!/usr/bin/env python
"""
Generate differentiated item descriptions for Qwen2 CoT reasoning.

The current pipeline uses identical template descriptions for all items,
making CoT output meaningless. This script assigns each item a deterministic
but differentiated profile (category, rating, city, review_count) based on
its index, so that Qwen2 can produce genuinely different causal attributes.

Output: item_descriptions.json  ->  {item_idx: description_text}
"""

import json
import hashlib
import argparse
import pickle
import os

# 25 realistic Yelp restaurant categories
CATEGORIES = [
    "Italian Restaurant, Pizza",
    "Chinese Restaurant, Dim Sum",
    "Japanese Restaurant, Sushi Bars",
    "Mexican Restaurant, Tacos",
    "American (Traditional), Burgers",
    "Fast Food, Sandwiches",
    "Coffee & Tea, Bakeries",
    "Breakfast & Brunch, American (Traditional)",
    "Indian Restaurant, Curry",
    "Thai Restaurant, Noodles",
    "Korean Restaurant, BBQ",
    "Vietnamese Restaurant, Pho",
    "Seafood, Steakhouses",
    "Mediterranean Restaurant, Greek",
    "French Restaurant, Bistro",
    "Barbeque, Southern",
    "Bars, Nightlife, American (Traditional)",
    "Pizza, Italian Restaurant",
    "Sandwiches, Delis",
    "Ice Cream & Frozen Yogurt, Desserts",
    "Cajun/Creole, Southern",
    "Spanish Restaurant, Tapas Bars",
    "Middle Eastern Restaurant, Mediterranean",
    "Ramen, Japanese Restaurant",
    "Buffet, Chinese Restaurant",
]

# 15 US cities
CITIES = [
    ("Philadelphia", "PA"),
    ("Nashville", "TN"),
    ("Portland", "OR"),
    ("Austin", "TX"),
    ("Chicago", "IL"),
    ("Phoenix", "AZ"),
    ("San Diego", "CA"),
    ("New Orleans", "LA"),
    ("Tampa", "FL"),
    ("Pittsburgh", "PA"),
    ("Tucson", "AZ"),
    ("Charlotte", "NC"),
    ("Las Vegas", "NV"),
    ("Cleveland", "OH"),
    ("Scottsdale", "AZ"),
]

# 20 review volume tiers (items with more reviews = more established)
REVIEW_TIERS = [
    15, 25, 35, 50, 65, 80, 100, 120, 150, 180,
    220, 260, 300, 350, 400, 470, 550, 650, 800, 1000,
]


def pseudo_random_int(seed, max_val):
    """Deterministic pseudo-random based on seed."""
    h = hashlib.md5(str(seed).encode()).hexdigest()
    return int(h, 16) % max_val


def pseudo_random_float(seed, lo, hi):
    """Deterministic pseudo-random float in [lo, hi]."""
    h = hashlib.md5(f"float_{seed}".encode()).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    return lo + frac * (hi - lo)


def generate_item_description(item_idx):
    """Generate a differentiated business description for one item."""
    cat = CATEGORIES[pseudo_random_int(f"cat_{item_idx}", len(CATEGORIES))]
    city, state = CITIES[pseudo_random_int(f"city_{item_idx}", len(CITIES))]
    reviews = REVIEW_TIERS[pseudo_random_int(f"reviews_{item_idx}", len(REVIEW_TIERS))]
    rating = round(pseudo_random_float(item_idx, 2.5, 5.0), 1)

    # Hash-based unique attributes
    extra_attrs = []
    extra_bits = pseudo_random_int(f"extra_{item_idx}", 32)
    if extra_bits & 1:
        extra_attrs.append("outdoor seating available")
    if extra_bits & 2:
        extra_attrs.append("offers delivery and takeout")
    if extra_bits & 4:
        extra_attrs.append("has vegetarian/vegan options")
    if extra_bits & 8:
        extra_attrs.append("live music on weekends")
    if extra_bits & 16:
        extra_attrs.append("family-friendly with kids menu")

    details = f"Notable: {', '.join(extra_attrs)}" if extra_attrs else "Notable: standard dining experience"

    desc = (f"Name: Business_{item_idx} | "
            f"Categories: {cat} | "
            f"Location: {city}, {state} | "
            f"Rating: {rating}/5.0, {reviews} reviews | "
            f"{details}")

    return desc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', type=str,
                        default='./dataset/yelp_llm_old_resplit')
    parser.add_argument('--output_path', type=str,
                        default=None)
    parser.add_argument('--num_items', type=int, default=None)
    args = parser.parse_args()

    # Load dataset info for num_items
    info_path = os.path.join(args.dataset_dir, 'dataset_info.json')
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        num_items = args.num_items or info.get('num_items', 0)
    else:
        num_items = args.num_items or 1000

    output_path = args.output_path or os.path.join(args.dataset_dir, 'item_descriptions.json')

    descriptions = {}
    for i in range(num_items):
        descriptions[str(i)] = generate_item_description(i)

    with open(output_path, 'w') as f:
        json.dump(descriptions, f, indent=2, ensure_ascii=False)

    # Show a few samples
    print(f"Generated {len(descriptions)} differentiated item descriptions -> {output_path}")
    print("\nSample descriptions:")
    for idx in [0, 500, 1000, 5000, num_items-1]:
        if str(idx) in descriptions:
            print(f"  [{idx}]: {descriptions[str(idx)][:120]}...")


if __name__ == '__main__':
    main()
