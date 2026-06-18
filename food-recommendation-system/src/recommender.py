"""
Food Recommendation Engine
Content-based filtering using cosine similarity over a multi-dimensional feature space.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


class FoodRecommender:
    """
    Content-based food recommendation system.

    Builds item profiles from structured food data (nutritional values,
    cuisine type, dietary tags) and matches users to food options via
    cosine similarity over a combined feature vector.
    """

    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.feature_matrix: Optional[np.ndarray] = None
        self.scaler = MinMaxScaler()
        self.tfidf = TfidfVectorizer(stop_words="english")
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Data loading & preprocessing
    # ------------------------------------------------------------------

    def load_data(self, filepath: str) -> "FoodRecommender":
        """Load food dataset from CSV."""
        self.df = pd.read_csv(filepath)
        print(f"[✓] Loaded {len(self.df)} food items from '{filepath}'")
        return self

    def load_dataframe(self, df: pd.DataFrame) -> "FoodRecommender":
        """Load food dataset from an existing DataFrame."""
        self.df = df.copy()
        print(f"[✓] Loaded {len(self.df)} food items from DataFrame")
        return self

    def preprocess(self) -> "FoodRecommender":
        """
        Vectorize and normalise the food dataset.

        Pipeline:
        1. Fill missing values.
        2. MinMax-scale numeric nutritional features.
        3. TF-IDF encode free-text tags (cuisine, dietary labels, ingredients).
        4. Concatenate into a single feature matrix.
        """
        if self.df is None:
            raise RuntimeError("No data loaded. Call load_data() first.")

        df = self.df.copy()

        # 1. Fill gaps
        numeric_cols = ["calories", "protein", "carbs", "fat", "fiber", "sugar"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())

        text_cols = ["cuisine", "dietary_tags", "ingredients"]
        for col in text_cols:
            if col in df.columns:
                df[col] = df[col].fillna("")

        # 2. Scale numeric features
        available_numeric = [c for c in numeric_cols if c in df.columns]
        numeric_matrix = np.zeros((len(df), len(numeric_cols)))
        if available_numeric:
            numeric_matrix[:, :len(available_numeric)] = self.scaler.fit_transform(
                df[available_numeric]
            )

        # 3. TF-IDF on combined text
        available_text = [c for c in text_cols if c in df.columns]
        if available_text:
            combined_text = df[available_text].apply(
                lambda row: " ".join(row.values.astype(str)), axis=1
            )
            text_matrix = self.tfidf.fit_transform(combined_text).toarray()
        else:
            text_matrix = np.zeros((len(df), 1))

        # 4. Concatenate
        self.feature_matrix = np.hstack([numeric_matrix, text_matrix])
        self._is_fitted = True
        print(f"[✓] Preprocessed: feature matrix shape = {self.feature_matrix.shape}")
        return self

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_preferences: dict,
        top_n: int = 5,
        dietary_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return the top-N food recommendations for a user.

        Parameters
        ----------
        user_preferences : dict
            Keys match dataset columns, e.g.:
            {
                "calories": 400, "protein": 30, "carbs": 50,
                "fat": 10, "fiber": 8, "sugar": 5,
                "cuisine": "italian",
                "dietary_tags": "vegetarian gluten-free",
                "ingredients": "tomato pasta basil"
            }
        top_n : int
            Number of recommendations to return.
        dietary_filter : str, optional
            Hard filter; only return items whose dietary_tags contain this string.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call preprocess() first.")

        user_df = pd.DataFrame([user_preferences])

        numeric_cols = ["calories", "protein", "carbs", "fat", "fiber", "sugar"]
        # Always build a full 6-column frame so the scaler (fitted on all 6) is happy
        user_full = pd.DataFrame(
            [{c: user_preferences.get(c, 0) for c in numeric_cols}]
        )
        scaled_full = self.scaler.transform(user_full.values)
        numeric_part = scaled_full  # shape (1, 6)

        text_cols = ["cuisine", "dietary_tags", "ingredients"]
        available_text = [c for c in text_cols if c in user_df.columns]
        if available_text:
            combined_text = user_df[available_text].fillna("").apply(
                lambda row: " ".join(row.values.astype(str)), axis=1
            )
            text_part = self.tfidf.transform(combined_text).toarray()
        else:
            text_part = np.zeros((1, self.feature_matrix.shape[1] - len(numeric_cols)))

        user_vector = np.hstack([numeric_part, text_part])
        similarities = cosine_similarity(user_vector, self.feature_matrix)[0]

        results = self.df.copy()
        results["similarity_score"] = similarities

        if dietary_filter and "dietary_tags" in results.columns:
            mask = results["dietary_tags"].str.contains(dietary_filter, case=False, na=False)
            results = results[mask]

        top = (
            results.sort_values("similarity_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

        display_cols = [
            c for c in ["name", "cuisine", "dietary_tags", "calories", "similarity_score"]
            if c in top.columns
        ]
        return top[display_cols]

    # ------------------------------------------------------------------
    # Item-to-item similarity
    # ------------------------------------------------------------------

    def get_similar_to(self, food_name: str, top_n: int = 5) -> pd.DataFrame:
        """Return foods most similar to a given item."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call preprocess() first.")
        if "name" not in self.df.columns:
            raise ValueError("Dataset must have a 'name' column.")

        matches = self.df[self.df["name"].str.lower() == food_name.lower()]
        if matches.empty:
            raise ValueError(f"'{food_name}' not found in dataset.")

        idx = matches.index[0]
        item_vector = self.feature_matrix[idx].reshape(1, -1)
        similarities = cosine_similarity(item_vector, self.feature_matrix)[0]

        results = self.df.copy()
        results["similarity_score"] = similarities
        top = (
            results[results["name"].str.lower() != food_name.lower()]
            .sort_values("similarity_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

        display_cols = [
            c for c in ["name", "cuisine", "dietary_tags", "calories", "similarity_score"]
            if c in top.columns
        ]
        return top[display_cols]

    def summary(self) -> dict:
        """Return a brief summary of the loaded dataset."""
        if self.df is None:
            return {}
        return {
            "total_items": len(self.df),
            "columns": list(self.df.columns),
            "cuisines": self.df["cuisine"].nunique() if "cuisine" in self.df.columns else "N/A",
            "fitted": self._is_fitted,
        }
