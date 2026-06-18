# 🍽️ AI-Based Food Recommendation System

A content-based filtering engine that matches users with food options based on dietary preferences and nutritional goals, using **cosine similarity** over a multi-dimensional feature space.

---

## ✨ Features

- **Content-based filtering** — item profiles built from nutritional data + semantic tags
- **Cosine similarity engine** — ranks foods by closeness to user preference vector
- **TF-IDF vectorization** — encodes cuisine type, dietary labels, and ingredients
- **MinMax normalization** — scales all numeric features onto a common range
- **Dietary hard-filter** — optional post-similarity filter (e.g. `vegan`, `gluten-free`)
- **Item-to-item similarity** — find foods similar to a named dish
- **CLI interface** — interactive terminal demo with `--filter`, `--top`, `--similar` flags

---

## 🛠️ Tech Stack

| Tool | Role |
|------|------|
| Python 3.10+ | Core language |
| Pandas | Data loading & preprocessing |
| NumPy | Numeric vector operations |
| scikit-learn | TF-IDF, MinMaxScaler, cosine_similarity |

---

## 📁 Project Structure

```
food-recommendation-system/
├── src/
│   ├── recommender.py       # FoodRecommender class (core engine)
│   ├── data_generator.py    # Sample dataset generator (30 foods)
│   └── __init__.py
├── tests/
│   └── test_recommender.py  # 16 unit tests (pytest)
├── notebooks/
│   └── exploration.py       # End-to-end usage demo
├── data/                    # Auto-generated on first run
├── main.py                  # CLI entrypoint
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & install

```bash
git clone https://github.com/your-username/food-recommendation-system.git
cd food-recommendation-system
pip install -r requirements.txt
```

### 2. Run the interactive CLI

```bash
python main.py
```

You'll be prompted for preferences (target calories, macros, cuisine, dietary tags, ingredients). The system generates the dataset automatically on first run.

### 3. Other CLI options

```bash
# Find foods similar to a named dish
python main.py --similar "Butter Chicken"

# Filter to vegan options, return top 8
python main.py --filter vegan --top 8

# Print dataset summary
python main.py --summary
```

---

## 🔍 How It Works

### 1. Data Preprocessing Pipeline

```
Raw CSV
   │
   ├── Numeric features (calories, protein, carbs, fat, fiber, sugar)
   │       └── MinMaxScaler → normalised to [0, 1]
   │
   ├── Text features (cuisine, dietary_tags, ingredients)
   │       └── TF-IDF Vectorizer → sparse term-weight matrix
   │
   └── np.hstack([numeric_matrix, text_matrix]) → unified feature matrix
```

### 2. Recommendation

```
User Preferences (dict)
   │
   └── Same pipeline (scaler.transform + tfidf.transform)
           │
           └── cosine_similarity(user_vector, feature_matrix)
                   │
                   └── Sort descending → top-N results
```

Cosine similarity measures the angle between two vectors — a score of **1.0** means identical preference profile; **0.0** means no overlap.

---

## 💻 Programmatic Usage

```python
from src.recommender import FoodRecommender
from src.data_generator import generate_dataset

# Build & fit
df = generate_dataset("data/foods.csv")
rec = FoodRecommender()
rec.load_dataframe(df).preprocess()

# Recommend
prefs = {
    "calories": 400,
    "protein": 30,
    "cuisine": "indian",
    "dietary_tags": "gluten-free high-protein",
    "ingredients": "chicken tomato spices",
}
print(rec.recommend(prefs, top_n=5))

# Item-to-item similarity
print(rec.get_similar_to("Butter Chicken", top_n=5))
```

**Sample output:**

```
                  name   cuisine          dietary_tags  calories  similarity_score
0        Butter Chicken    indian  gluten-free high-...       490          0.9231
1     Paneer Tikka Masala  indian  vegetarian gluten...       520          0.8714
2       Chickpea Curry    indian  vegan gluten-free ...       350          0.8102
3  Grilled Chicken Salad  american  high-protein low...       320          0.7843
4           Lamb Kebab  middle-eastern  gluten-free h...  480          0.7610
```

---

## 🧪 Tests

```bash
# Run all 16 unit tests
pytest tests/ -v

# With coverage
pip install pytest-cov
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 🔮 Potential Extensions

- **Collaborative filtering** — blend user-user or item-item CF signals
- **User feedback loop** — upvotes/downvotes update preference weights
- **REST API** — wrap with FastAPI for production deployment
- **Larger dataset** — integrate with Open Food Facts or USDA FoodData Central
- **Streamlit UI** — visual dashboard for exploring recommendations

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
