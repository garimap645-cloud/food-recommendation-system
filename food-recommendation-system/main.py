"""
CLI demo for the Food Recommendation System.

Usage:
    python main.py
    python main.py --similar "Butter Chicken"
    python main.py --filter vegan --top 8
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.recommender import FoodRecommender
from src.data_generator import generate_dataset


DATA_PATH = "data/foods.csv"


def build_recommender() -> FoodRecommender:
    """Bootstrap: generate data if missing, then fit the model."""
    if not os.path.exists(DATA_PATH):
        print("[i] Dataset not found — generating sample data...")
        generate_dataset(DATA_PATH)

    rec = FoodRecommender()
    rec.load_data(DATA_PATH).preprocess()
    return rec


def interactive_mode(rec: FoodRecommender, top_n: int, dietary_filter: str | None):
    """Prompt the user for preferences and print recommendations."""
    print("\n" + "="*55)
    print("  🍽️  Food Recommendation System — Interactive Mode")
    print("="*55)
    print("Enter your preferences below (press Enter to skip).\n")

    def _ask_float(prompt, default=None):
        raw = input(f"  {prompt}: ").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print(f"    ⚠  Invalid number — using default ({default})")
            return default

    calories  = _ask_float("Target calories  (e.g. 400)", 400)
    protein   = _ask_float("Min protein (g)  (e.g. 25)",  25)
    carbs     = _ask_float("Max carbs   (g)  (e.g. 50)",  50)
    fat       = _ask_float("Max fat     (g)  (e.g. 15)",  15)
    fiber     = _ask_float("Min fiber   (g)  (e.g. 5)",   5)
    cuisine   = input("  Preferred cuisine (e.g. indian / italian): ").strip()
    diet_tags = input("  Dietary tags      (e.g. vegan gluten-free): ").strip()
    ingreds   = input("  Favourite ingredients (e.g. chicken tomato): ").strip()

    prefs = {
        "calories": calories, "protein": protein, "carbs": carbs,
        "fat": fat, "fiber": fiber,
        "cuisine": cuisine, "dietary_tags": diet_tags, "ingredients": ingreds,
    }

    print(f"\n[→] Finding your top {top_n} recommendations...\n")
    results = rec.recommend(prefs, top_n=top_n, dietary_filter=dietary_filter or (diet_tags or None))

    if results.empty:
        print("  No matching foods found. Try relaxing your filters.")
    else:
        print(results.to_string(index=True))
    print()


def similar_mode(rec: FoodRecommender, food_name: str, top_n: int):
    """Show foods similar to a named item."""
    print(f"\n[→] Finding foods similar to '{food_name}'...\n")
    try:
        results = rec.get_similar_to(food_name, top_n=top_n)
        print(results.to_string(index=True))
    except ValueError as e:
        print(f"  ✗ {e}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Food Recommendation System")
    parser.add_argument("--similar", metavar="FOOD", help="Show items similar to a named food")
    parser.add_argument("--filter",  metavar="TAG",  help="Hard dietary filter (e.g. vegan)")
    parser.add_argument("--top",     metavar="N", type=int, default=5, help="Number of results (default: 5)")
    parser.add_argument("--summary", action="store_true", help="Print dataset summary and exit")
    args = parser.parse_args()

    rec = build_recommender()

    if args.summary:
        print("\nDataset Summary:", rec.summary())
        return

    if args.similar:
        similar_mode(rec, args.similar, args.top)
    else:
        interactive_mode(rec, args.top, args.filter)


if __name__ == "__main__":
    main()
