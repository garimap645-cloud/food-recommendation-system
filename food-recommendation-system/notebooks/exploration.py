"""
Exploration script — run as a plain Python file or convert to Jupyter notebook.
Demonstrates: data loading, model fitting, recommendations, and similarity search.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from src.recommender import FoodRecommender
from src.data_generator import generate_dataset

# 1. Generate and load data
df = generate_dataset("../data/foods.csv")
print("\nSample rows:")
print(df.head(3).to_string())

# 2. Fit the recommender
rec = FoodRecommender()
rec.load_dataframe(df).preprocess()
print("\nModel summary:", rec.summary())

# 3. User-based recommendation
prefs = {
    "calories": 400,
    "protein": 30,
    "carbs": 45,
    "fat": 12,
    "fiber": 8,
    "cuisine": "indian",
    "dietary_tags": "gluten-free high-protein",
    "ingredients": "chicken spices tomato",
}

print("\nTop 5 recommendations for a high-protein Indian meal:\n")
print(rec.recommend(prefs, top_n=5).to_string())

# 4. Vegan filter
print("\nTop 5 vegan recommendations:\n")
print(rec.recommend({"calories": 350, "fiber": 10}, top_n=5, dietary_filter="vegan").to_string())

# 5. Item-to-item similarity
print("\nFoods similar to 'Butter Chicken':\n")
print(rec.get_similar_to("Butter Chicken", top_n=5).to_string())
