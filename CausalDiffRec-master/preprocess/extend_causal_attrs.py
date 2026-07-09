#!/usr/bin/env python
"""
Extend partial CoT causal attributes to cover ALL items.

For items WITHOUT CoT data: derive canonical vectors from item_descriptions.json
which has category, rating, review_count and notable features.
For items WITH CoT data: keep the real Qwen2 output.

Output: llm_causal_attrs_full.json covering all items.
"""
import json
import argparse
import os


def description_to_causal_attrs(desc):
    """Convert item description text to approximate causal attributes."""
    attrs = {}

    parts = dict(p.split(': ', 1) for p in desc.split(' | ') if ': ' in p)

    # Map rating and reviews
    rating_str = parts.get('Rating', '4.0/5.0')
    try:
        rating = float(rating_str.split('/')[0])
        # Map rating to overall attribute
        attrs['overall_quality'] = round((rating - 2.5) / 2.5 * 10 - 5)  # 2.5->-5, 5.0->5
    except (ValueError, IndexError):
        attrs['overall_quality'] = 1

    review_str = parts.get('Rating', '')
    try:
        reviews = int(review_str.split(', ')[1].split(' ')[0]) if ', ' in review_str else 100
        if reviews > 500:
            attrs['consistency'] = 4
        elif reviews > 200:
            attrs['consistency'] = 3
        elif reviews > 50:
            attrs['consistency'] = 1
        else:
            attrs['consistency'] = 0
    except (ValueError, IndexError):
        attrs['consistency'] = 0

    # Map categories
    categories = parts.get('Categories', 'Restaurant')
    cats_lower = categories.lower()

    category_dim_mapping = {
        'italian': ['food_quality', 'authenticity', 'atmosphere'],
        'chinese': ['food_quality', 'authenticity', 'speed_of_service'],
        'japanese': ['food_quality', 'authenticity', 'atmosphere'],
        'mexican': ['food_quality', 'authenticity', 'price_value'],
        'american': ['food_quality', 'portion_size', 'family_friendly'],
        'fast food': ['speed_of_service', 'price_value', 'consistency'],
        'coffee': ['food_quality', 'atmosphere', 'speed_of_service'],
        'breakfast': ['food_quality', 'wait_time', 'price_value'],
        'indian': ['food_quality', 'authenticity', 'menu_variety'],
        'thai': ['food_quality', 'authenticity', 'speed_of_service'],
        'korean': ['food_quality', 'authenticity', 'atmosphere'],
        'vietnamese': ['food_quality', 'authenticity', 'price_value'],
        'seafood': ['food_quality', 'atmosphere', 'price_value'],
        'mediterranean': ['food_quality', 'authenticity', 'dietary_options'],
        'french': ['food_quality', 'atmosphere', 'romantic_ambiance'],
        'barbeque': ['food_quality', 'atmosphere', 'portion_size'],
        'bbq': ['food_quality', 'atmosphere', 'portion_size'],
        'bar': ['atmosphere', 'noise_level', 'trendy_factor'],
        'pizza': ['food_quality', 'speed_of_service', 'price_value'],
        'sandwich': ['food_quality', 'speed_of_service', 'price_value'],
        'ice cream': ['food_quality', 'price_value', 'family_friendly'],
        'dessert': ['food_quality', 'price_value', 'romantic_ambiance'],
        'cajun': ['food_quality', 'authenticity', 'atmosphere'],
        'creole': ['food_quality', 'authenticity', 'atmosphere'],
        'spanish': ['food_quality', 'authenticity', 'atmosphere'],
        'tapas': ['food_quality', 'atmosphere', 'menu_variety'],
        'middle eastern': ['food_quality', 'authenticity', 'menu_variety'],
        'ramen': ['food_quality', 'speed_of_service', 'price_value'],
        'buffet': ['menu_variety', 'price_value', 'portion_size'],
        'sushi': ['food_quality', 'authenticity', 'atmosphere'],
        'steakhouse': ['food_quality', 'atmosphere', 'price_value'],
        'southern': ['food_quality', 'atmosphere', 'family_friendly'],
    }

    matched_dims = []
    for key, dims in category_dim_mapping.items():
        if key in cats_lower:
            matched_dims.extend(dims)

    if not matched_dims:
        matched_dims = ['food_quality', 'service_quality', 'atmosphere', 'price_value']

    for dim in list(set(matched_dims))[:6]:
        if dim not in attrs:
            attrs[dim] = 3  # default positive

    # Map notable features
    notable = parts.get('Notable', '')
    if 'outdoor seating' in notable:
        attrs['atmosphere'] = max(attrs.get('atmosphere', 2), 4)
    if 'delivery' in notable or 'takeout' in notable:
        attrs['speed_of_service'] = max(attrs.get('speed_of_service', 2), 4)
    if 'vegetarian' in notable or 'vegan' in notable:
        attrs['dietary_options'] = 4
    if 'live music' in notable:
        attrs['atmosphere'] = max(attrs.get('atmosphere', 2), 5)
        attrs['noise_level'] = 2  # live music = some noise
    if 'family-friendly' in notable:
        attrs['family_friendly'] = 5
        attrs['noise_level'] = attrs.get('noise_level', 0)

    return {
        'business_type': categories.split(',')[0].strip() if categories else 'Restaurant',
        'causal_attributes': attrs,
        '_derived_from_description': True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--causal_attrs_path', type=str,
                        default='./dataset/yelp_llm_old_resplit/llm_causal_attrs_real.json')
    parser.add_argument('--descriptions_path', type=str,
                        default='./dataset/yelp_llm_old_resplit/item_descriptions.json')
    parser.add_argument('--output_path', type=str,
                        default='./dataset/yelp_llm_old_resplit/llm_causal_attrs_full.json')
    parser.add_argument('--num_items', type=int, default=None)
    args = parser.parse_args()

    # Load real CoT attrs
    with open(args.causal_attrs_path) as f:
        cot_attrs = json.load(f)
    print(f"Loaded {len(cot_attrs)} CoT causal attr sets")

    # Load descriptions
    with open(args.descriptions_path) as f:
        descriptions = json.load(f)
    print(f"Loaded {len(descriptions)} item descriptions")

    # Build full attrs
    full_attrs = {}
    cot_count = 0
    desc_count = 0

    max_items = args.num_items or max(
        max(int(k) for k in cot_attrs.keys()),
        max(int(k) for k in descriptions.keys())
    ) + 1

    for item_idx in range(max_items):
        key = str(item_idx)
        if key in cot_attrs:
            full_attrs[key] = cot_attrs[key]
            cot_count += 1
        elif key in descriptions:
            full_attrs[key] = description_to_causal_attrs(descriptions[key])
            desc_count += 1

    with open(args.output_path, 'w') as f:
        json.dump(full_attrs, f, indent=2, ensure_ascii=False)

    print(f"Full attrs: {len(full_attrs)} items")
    print(f"  CoT: {cot_count}")
    print(f"  Description-derived: {desc_count}")
    print(f"  Saved to {args.output_path}")


if __name__ == '__main__':
    main()
