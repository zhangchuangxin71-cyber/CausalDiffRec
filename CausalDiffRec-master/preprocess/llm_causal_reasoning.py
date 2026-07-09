"""
LLM Causal Reasoning: Extract causal variables from item descriptions
using Qwen2-1.5B-Instruct with Chain-of-Thought prompting.

This replaces the original "LLM as text encoder (mean pooling)" approach
with genuine causal reasoning: the LLM analyzes business descriptions to
identify WHY customers choose (or avoid) a business, producing structured
causal attributes like "food_quality=4", "price_value=2", etc.

Usage:
    python -m preprocess.llm_causal_reasoning \
        --model_path /path/to/Qwen2-1.5B-Instruct \
        --id_mapping_path ./dataset/yelp_llm/id_mapping.pkl \
        --dataset_info_path ./dataset/yelp_llm/dataset_info.json \
        --output_path ./dataset/yelp_llm/llm_causal_attrs.json \
        --max_items 50  # for testing; remove for full run
"""

import json
import os
import re
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


# ---------------------------------------------------------------------------
# CoT Prompt templates
# ---------------------------------------------------------------------------

COT_PROMPT_ITEM = """You are a Yelp business analyst. Analyze the following business and identify the causal factors that would make a customer choose or avoid it.

Business: {business_text}

Step-by-step reasoning:
1. Business type and category
2. What do customers value most for this type of business?
3. Based on the rating and review volume, what is the likely quality signal?
4. Extract 5-8 specific causal attributes (e.g., food quality, service speed, ambiance, value for money, cleanliness, authenticity, wait time, noise level, parking, staff friendliness)

For each attribute, assign a score from -5 (strongly negative) to 5 (strongly positive).

Output a single valid JSON object only (no markdown, no extra text):
{{"business_type": "<type>", "causal_attributes": {{"<attr>": <score>, ...}}}}"""

BRAND_NAME_KEYWORDS = [
    "McDonald's", "Starbucks", "Subway", "Pizza Hut", "Burger King",
    "Taco Bell", "KFC", "Wendy's", "Chipotle", "Panera Bread",
    "Walmart", "Target", "Costco", "Walgreens", "CVS",
    "Planet Fitness", "Anytime Fitness", "Jiffy Lube",
]

BUSINESS_CATEGORY_HINTS = {
    "Restaurants": "food quality, service speed, ambiance, price value, menu variety",
    "Fast Food": "speed, price, consistency, cleanliness, drive-through",
    "Coffee & Tea": "coffee quality, ambiance, wifi, seating, service",
    "Bars": "drink quality, atmosphere, crowd, music, prices",
    "Pizza": "taste, delivery speed, crust quality, price, toppings variety",
    "Italian": "authenticity, pasta quality, sauce, ambiance, service",
    "Chinese": "authenticity, flavor, portion size, price, delivery",
    "Japanese": "freshness, sushi quality, authenticity, presentation, price",
    "Mexican": "authenticity, spice level, salsa quality, price, portions",
    "American (Traditional)": "comfort food quality, portions, price, service, atmosphere",
    "Sandwiches": "bread quality, ingredients freshness, speed, price, variety",
    "Breakfast & Brunch": "food quality, wait time, coffee, pancakes, price",
    "Bakeries": "freshness, pastry quality, bread variety, coffee, price",
    "Shopping": "product variety, price, staff help, store layout, parking",
    "Grocery": "freshness, price, selection, cleanliness, location",
    "Home Services": "quality, reliability, price, punctuality, professionalism",
    "Beauty & Spas": "service quality, cleanliness, ambiance, price, skill",
    "Fitness & Instruction": "equipment, cleanliness, trainers, price, hours",
    "Health & Medical": "doctor quality, wait time, staff, facility, insurance",
    "Automotive": "honesty, price, speed, quality, communication",
    "Hotels & Travel": "cleanliness, location, price, service, amenities",
    "Nightlife": "atmosphere, music, crowd, drinks, entry price",
    "Active Life": "facility quality, price, location, variety, staff",
    "Arts & Entertainment": "show quality, seating, price, parking, concessions",
    "Pets": "care quality, price, cleanliness, staff, availability",
    "Local Services": "quality, reliability, price, responsiveness, professionalism",
}

CATEGORY_TO_CUISINE = {
    "Italian": "Italian",
    "Chinese": "Chinese",
    "Japanese": "Japanese",
    "Mexican": "Mexican",
    "Indian": "Indian",
    "Thai": "Thai",
    "Korean": "Korean",
    "Vietnamese": "Vietnamese",
    "Mediterranean": "Mediterranean",
    "French": "French",
    "Greek": "Greek",
    "Spanish": "Spanish",
    "Middle Eastern": "Middle Eastern",
    "Caribbean": "Caribbean",
    "Sushi Bars": "Japanese",
    "Ramen": "Japanese",
    "Dim Sum": "Chinese",
    "Szechuan": "Chinese",
    "Cantonese": "Chinese",
    "Tapas Bars": "Spanish",
    "Pizza": "Italian",
    "Steakhouses": "Steakhouse",
    "Seafood": "Seafood",
    "Barbeque": "BBQ",
    "Soul Food": "Southern",
    "Cajun/Creole": "Cajun",
    "Southern": "Southern",
}


def get_category_hint(categories_str):
    """Map Yelp category string to domain-specific causal dimension hints."""
    if not categories_str:
        return "food quality, service, price, ambiance"
    cats = [c.strip() for c in categories_str.split(',')]
    hints = []
    for cat in cats:
        for key, hint in BUSINESS_CATEGORY_HINTS.items():
            if key.lower() in cat.lower():
                if hint not in hints:
                    hints.append(hint)
    if not hints:
        for cat in cats:
            for key, hint in CATEGORY_TO_CUISINE.items():
                if key.lower() in cat.lower():
                    hints.append(BUSINESS_CATEGORY_HINTS.get(
                        "Restaurants", "food quality, service, ambiance, price"))
                    break
    return '; '.join(hints[:4]) if hints else "food quality, service, price, ambiance"


def build_item_text(item_id, business_info, id_to_biz):
    """Build rich description text from available business metadata."""
    biz_id = id_to_biz.get(str(item_id)) or id_to_biz.get(item_id)
    if biz_id and biz_id in business_info:
        info = business_info[biz_id]
    else:
        info = {}

    parts = []
    name = info.get('name', f'Business_{item_id}')
    parts.append(f"Name: {name}")

    if info.get('categories'):
        cats = info['categories']
        if isinstance(cats, list):
            cats = ', '.join(cats)
        parts.append(f"Categories: {cats}")

    if info.get('city'):
        parts.append(f"Location: {info['city']}" +
                     (f", {info['state']}" if info.get('state') else ""))

    if info.get('stars'):
        parts.append(f"Rating: {info['stars']}/5 stars, {info.get('review_count', 0)} reviews")

    # Add category-specific hints for better CoT reasoning
    categories_str = info.get('categories', '')
    if isinstance(categories_str, list):
        categories_str = ', '.join(categories_str)
    hints = get_category_hint(categories_str)
    parts.append(f"Relevant factors: {hints}")

    return ' | '.join(parts)


def load_qwen_instruct(model_path, device='cuda'):
    """Load Qwen2-1.5B-Instruct for text generation."""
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


def parse_cot_response(response_text):
    """Extract JSON from model response with fallback strategies."""
    # Strategy 1: Direct JSON parse
    try:
        text = response_text.strip()
        # Remove markdown code fences if present
        if text.startswith('```'):
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Find JSON object with regex
    json_match = re.search(r'\{[^{}]*"business_type"[^{}]*"causal_attributes"[^{}]*\{[^{}]*\}[^{}]*\}',
                           response_text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    # Strategy 3: Looser match - find the outermost braces
    brace_start = response_text.find('{')
    brace_end = response_text.rfind('}')
    if brace_start >= 0 and brace_end > brace_start:
        try:
            return json.loads(response_text[brace_start:brace_end + 1])
        except json.JSONDecodeError:
            pass

    return None


def extract_item_causal_attrs(item_texts, tokenizer, model, device='cuda',
                               batch_size=1, max_new_tokens=256):
    """
    Run CoT causal reasoning for each item.

    Args:
        item_texts: list of (item_id, business_text) tuples
        tokenizer: Qwen2 tokenizer
        model: Qwen2 model
        device: 'cuda' or 'cpu'
        batch_size: generation batch size (small for CoT)
        max_new_tokens: max tokens for response

    Returns:
        dict: item_id -> {"business_type": ..., "causal_attributes": {...}}
    """
    results = {}
    texts = [t for _, t in item_texts]

    for i in tqdm(range(0, len(texts), batch_size), desc='LLM CoT reasoning'):
        batch_texts = texts[i:i + batch_size]
        batch_ids = [item_texts[j][0] for j in range(i, min(i + batch_size, len(texts)))]

        for idx, (item_id, text) in enumerate(zip(batch_ids, batch_texts)):
            prompt = COT_PROMPT_ITEM.format(business_text=text)

            messages = [
                {"role": "system", "content": "You are a precise business analyst. Output only valid JSON."},
                {"role": "user", "content": prompt},
            ]

            try:
                text_input = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(text_input, return_tensors='pt', truncation=True,
                                   max_length=2048).to(device)

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.3,
                        top_p=0.9,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                response = tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                parsed = parse_cot_response(response)

                if parsed and 'causal_attributes' in parsed:
                    results[item_id] = parsed
                else:
                    # Fallback: use category heuristics
                    results[item_id] = fallback_causal_attrs(text)

            except Exception as e:  # noqa: BLE001
                print(f"  Error processing item {item_id}: {e}")
                results[item_id] = fallback_causal_attrs(text)

            # Clear GPU cache periodically
            if idx % 10 == 0:
                torch.cuda.empty_cache()

    return results


def fallback_causal_attrs(item_text):
    """
    Fallback: generate approximate causal attributes from text heuristics
    when CoT generation fails. Extracts hints from category and rating.
    """
    attrs = {}
    parts = item_text.split(' | ')

    for part in parts:
        if part.startswith('Categories:'):
            cats = part.replace('Categories:', '').strip()
            hints = get_category_hint(cats)
            for h in hints.split(', '):
                attrs[h.strip()] = 2  # default positive
        elif part.startswith('Rating:'):
            try:
                rating_str = part.split('/')[0].replace('Rating:', '').strip()
                rating = float(rating_str)
                attrs['overall_quality'] = int((rating - 3) * 2.5)  # 3->0, 5->5
            except (ValueError, IndexError):
                attrs['overall_quality'] = 2

    if not attrs:
        attrs = {'general_quality': 2, 'service': 2, 'price_value': 2}

    return {
        'business_type': 'unknown',
        'causal_attributes': attrs,
        '_fallback': True,
    }


def compute_user_causal_vector(user_id, interacted_items, item_causal_attrs,
                                canonical_dims, weights=None):
    """
    Compute user causal preference vector as weighted average of
    interacted items' causal attribute vectors.
    """
    dim_to_idx = {d: i for i, d in enumerate(canonical_dims)}
    vec = {d: 0.0 for d in canonical_dims}
    total_weight = 0.0

    for i, item_id in enumerate(interacted_items):
        if item_id not in item_causal_attrs:
            continue
        attrs = item_causal_attrs[item_id].get('causal_attributes', {})
        w = weights[i] if weights else 1.0

        for attr, score in attrs.items():
            # Map free-text attr to canonical dim via substring match
            matched = False
            for dim in canonical_dims:
                if dim.replace('_', ' ') in attr.lower() or attr.lower() in dim.replace('_', ' '):
                    vec[dim] += score * w
                    matched = True
                    break
            if not matched:
                # Put unmatched into 'general_quality' or closest match
                if isinstance(score, (int, float)):
                    vec.get('overall_experience', vec.get('general_quality', 0))
                    # Just accumulate to a catch-all
                    for dim in canonical_dims:
                        if dim == 'overall_experience':
                            vec[dim] += score * w * 0.5
                            break

        total_weight += w

    if total_weight > 0:
        vec = {d: v / total_weight for d, v in vec.items()}

    return vec


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LLM CoT causal reasoning')
    parser.add_argument('--model_path', type=str,
                        default='/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/Qwen2-1.5B-Instruct')
    parser.add_argument('--id_mapping_path', type=str,
                        default='./dataset/yelp_llm/id_mapping.pkl')
    parser.add_argument('--dataset_info_path', type=str,
                        default='./dataset/yelp_llm/dataset_info.json')
    parser.add_argument('--output_path', type=str,
                        default='./dataset/yelp_llm/llm_causal_attrs.json')
    parser.add_argument('--max_items', type=int, default=None,
                        help='Cap number of items for testing')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--item_descriptions_path', type=str, default=None,
                        help='Path to item_descriptions.json from gen_item_descriptions.py')
    args = parser.parse_args()

    print(f"Loading Qwen2 model from {args.model_path}...")
    tokenizer, model = load_qwen_instruct(args.model_path, args.device)
    print("Model loaded.")

    # Load dataset info for numbers
    with open(args.dataset_info_path, 'r') as f:
        info = json.load(f)
    num_items = info.get('num_items', 0)

    # Load item descriptions (from gen_item_descriptions.py if available)
    if args.item_descriptions_path and os.path.exists(args.item_descriptions_path):
        print(f"Loading pre-generated item descriptions from {args.item_descriptions_path}...")
        with open(args.item_descriptions_path, 'r') as f:
            desc_dict = json.load(f)
        item_texts = [(int(k), v) for k, v in desc_dict.items()]
    else:
        # Fallback: uniform template (produces undifferentiated anchors)
        print("WARNING: No item_descriptions.json found, using generic template (low-quality anchors)")
        item_texts = [(i, f"Name: Business_{i} | Categories: Restaurant | Location: Yelp City | Rating: 4.0/5, 100 reviews")
                      for i in range(num_items)]

    if args.max_items:
        item_texts = item_texts[:args.max_items]
        print(f"Limited to {len(item_texts)} items for testing")

    print(f"Running CoT causal reasoning on {len(item_texts)} items...")
    results = extract_item_causal_attrs(
        item_texts, tokenizer, model, args.device,
        batch_size=args.batch_size
    )

    # Convert keys to int for JSON serialization
    output = {str(k): v for k, v in results.items()}

    with open(args.output_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(output)} causal attribute sets to {args.output_path}")
    print(f"Fallback rate: {sum(1 for v in output.values() if v.get('_fallback'))}/{len(output)}")
