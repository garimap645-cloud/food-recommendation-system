"""
Sample dataset generator for development and testing.
Produces a realistic food CSV with nutritional data, cuisine tags, and dietary labels.
"""

import pandas as pd
import numpy as np
import os

FOODS = [
    # name, cuisine, dietary_tags, calories, protein, carbs, fat, fiber, sugar, ingredients
    ("Grilled Chicken Salad",   "american",   "high-protein low-carb gluten-free", 320, 38, 12, 10, 4, 3,  "chicken lettuce tomato cucumber olive-oil"),
    ("Spaghetti Carbonara",     "italian",    "vegetarian",                         620, 22, 75, 24, 3, 4,  "pasta egg pecorino pancetta black-pepper"),
    ("Vegetable Stir Fry",      "chinese",    "vegan gluten-free low-calorie",      210, 8,  30, 6,  6, 8,  "broccoli carrot bell-pepper soy-sauce ginger garlic"),
    ("Butter Chicken",          "indian",     "gluten-free high-protein",           490, 34, 18, 28, 2, 6,  "chicken tomato cream butter spices"),
    ("Avocado Toast",           "american",   "vegan high-fiber",                   290, 8,  32, 14, 8, 2,  "bread avocado lemon salt pepper"),
    ("Salmon Teriyaki",         "japanese",   "gluten-free high-protein omega3",    410, 42, 14, 18, 1, 10, "salmon soy-sauce mirin sugar ginger"),
    ("Falafel Wrap",            "middle-eastern","vegan high-fiber",                380, 14, 52, 12, 9, 4,  "chickpea herbs spices pita tahini"),
    ("Margherita Pizza",        "italian",    "vegetarian",                         700, 28, 86, 22, 4, 8,  "dough tomato mozzarella basil olive-oil"),
    ("Quinoa Buddha Bowl",      "fusion",     "vegan gluten-free high-fiber",       420, 16, 58, 14, 10, 6, "quinoa roasted-veggies chickpea tahini lemon"),
    ("Beef Tacos",              "mexican",    "high-protein",                       540, 32, 42, 22, 5, 4,  "beef tortilla salsa cheese lettuce"),
    ("Greek Salad",             "greek",      "vegetarian gluten-free low-calorie", 230, 7,  14, 16, 3, 6,  "tomato cucumber olives feta red-onion olive-oil"),
    ("Pad Thai",                "thai",       "gluten-free",                        520, 20, 68, 16, 3, 8,  "rice-noodle shrimp egg bean-sprout peanut"),
    ("Lentil Soup",             "middle-eastern","vegan gluten-free high-fiber",    280, 18, 44, 4,  14, 5, "lentils carrot onion cumin turmeric"),
    ("Eggs Benedict",           "american",   "vegetarian high-protein",            460, 22, 28, 28, 1, 2,  "egg english-muffin hollandaise ham"),
    ("Miso Ramen",              "japanese",   "high-protein",                       580, 26, 72, 18, 4, 6,  "ramen-noodle pork miso egg nori"),
    ("Chickpea Curry",          "indian",     "vegan gluten-free high-fiber",       350, 14, 52, 10, 12, 6, "chickpea tomato coconut-milk spices"),
    ("Turkey Sandwich",         "american",   "high-protein low-fat",               380, 30, 38, 8,  3, 4,  "turkey bread lettuce tomato mustard"),
    ("Mushroom Risotto",        "italian",    "vegetarian gluten-free",             510, 14, 72, 16, 3, 4,  "arborio-rice mushroom parmesan white-wine"),
    ("Shrimp Tacos",            "mexican",    "gluten-free high-protein",           420, 28, 40, 14, 4, 5,  "shrimp tortilla coleslaw lime salsa"),
    ("Acai Bowl",               "brazilian",  "vegan high-fiber antioxidant",       360, 6,  62, 10, 8, 28, "acai banana granola berries coconut"),
    ("Chicken Pho",             "vietnamese", "gluten-free high-protein",           390, 32, 48, 6,  2, 4,  "rice-noodle chicken broth herbs bean-sprout"),
    ("Black Bean Burrito",      "mexican",    "vegan high-fiber",                   460, 16, 68, 10, 14, 3, "black-bean rice tortilla salsa guacamole"),
    ("Caprese Salad",           "italian",    "vegetarian gluten-free low-calorie", 220, 12, 8,  16, 1, 6,  "tomato mozzarella basil olive-oil balsamic"),
    ("Oatmeal with Berries",    "american",   "vegan high-fiber low-fat",           280, 8,  52, 4,  8, 14, "oats blueberry strawberry honey almond-milk"),
    ("Lamb Kebab",              "middle-eastern","gluten-free high-protein",        480, 38, 10, 28, 2, 4,  "lamb spices onion pepper tomato"),
    ("Tofu Scramble",           "american",   "vegan gluten-free high-protein",     290, 22, 14, 16, 4, 3,  "tofu turmeric spinach bell-pepper nutritional-yeast"),
    ("Beef Pho",                "vietnamese", "gluten-free high-protein",           430, 36, 48, 10, 2, 4,  "rice-noodle beef broth star-anise herbs"),
    ("Paneer Tikka Masala",     "indian",     "vegetarian gluten-free",             520, 24, 22, 32, 3, 8,  "paneer tomato cream spices"),
    ("Caesar Salad",            "american",   "vegetarian",                         310, 10, 14, 24, 2, 3,  "romaine parmesan croutons caesar-dressing"),
    ("Smoked Salmon Bagel",     "american",   "high-protein omega3",                430, 26, 44, 14, 2, 6,  "bagel smoked-salmon cream-cheese capers onion"),
]

def generate_dataset(output_path: str = "data/foods.csv") -> pd.DataFrame:
    """Generate and save the sample food dataset."""
    columns = ["name","cuisine","dietary_tags","calories","protein","carbs","fat","fiber","sugar","ingredients"]
    df = pd.DataFrame(FOODS, columns=columns)

    # Add slight random noise for realism
    rng = np.random.default_rng(42)
    for col in ["calories","protein","carbs","fat","fiber","sugar"]:
        noise = rng.integers(-5, 6, size=len(df))
        df[col] = (df[col] + noise).clip(lower=0)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[✓] Dataset saved to '{output_path}' ({len(df)} rows)")
    return df


if __name__ == "__main__":
    generate_dataset()
