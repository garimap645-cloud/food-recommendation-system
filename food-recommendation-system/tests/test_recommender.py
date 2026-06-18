"""
Unit tests for FoodRecommender.
Run with: pytest tests/
"""

import pytest
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.recommender import FoodRecommender
from src.data_generator import generate_dataset, FOODS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    columns = ["name","cuisine","dietary_tags","calories","protein",
               "carbs","fat","fiber","sugar","ingredients"]
    return pd.DataFrame(FOODS, columns=columns)


@pytest.fixture(scope="module")
def fitted_rec(sample_df) -> FoodRecommender:
    rec = FoodRecommender()
    rec.load_dataframe(sample_df).preprocess()
    return rec


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDataLoading:
    def test_load_dataframe(self, sample_df):
        rec = FoodRecommender()
        rec.load_dataframe(sample_df)
        assert rec.df is not None
        assert len(rec.df) == len(FOODS)

    def test_summary_before_fit(self, sample_df):
        rec = FoodRecommender()
        rec.load_dataframe(sample_df)
        s = rec.summary()
        assert s["total_items"] == len(FOODS)
        assert s["fitted"] is False


class TestPreprocessing:
    def test_feature_matrix_shape(self, fitted_rec, sample_df):
        assert fitted_rec.feature_matrix is not None
        assert fitted_rec.feature_matrix.shape[0] == len(sample_df)

    def test_fitted_flag(self, fitted_rec):
        assert fitted_rec._is_fitted is True

    def test_preprocess_without_data_raises(self):
        rec = FoodRecommender()
        with pytest.raises(RuntimeError):
            rec.preprocess()


class TestRecommendations:
    def test_recommend_returns_dataframe(self, fitted_rec):
        prefs = {"calories": 400, "protein": 30, "cuisine": "indian",
                 "dietary_tags": "gluten-free", "ingredients": "chicken"}
        result = fitted_rec.recommend(prefs, top_n=5)
        assert isinstance(result, pd.DataFrame)
        assert len(result) <= 5

    def test_recommend_has_similarity_score(self, fitted_rec):
        prefs = {"calories": 300, "carbs": 50}
        result = fitted_rec.recommend(prefs, top_n=3)
        assert "similarity_score" in result.columns

    def test_similarity_scores_between_0_and_1(self, fitted_rec):
        prefs = {"calories": 500, "protein": 20}
        result = fitted_rec.recommend(prefs, top_n=5)
        assert result["similarity_score"].between(0, 1).all()

    def test_recommend_descending_order(self, fitted_rec):
        prefs = {"cuisine": "italian", "ingredients": "pasta"}
        result = fitted_rec.recommend(prefs, top_n=5)
        scores = result["similarity_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_dietary_filter(self, fitted_rec):
        prefs = {"calories": 350}
        result = fitted_rec.recommend(prefs, top_n=10, dietary_filter="vegan")
        if not result.empty:
            assert result["dietary_tags"].str.contains("vegan", case=False).all()

    def test_recommend_without_fit_raises(self, sample_df):
        rec = FoodRecommender()
        rec.load_dataframe(sample_df)
        with pytest.raises(RuntimeError):
            rec.recommend({"calories": 400})


class TestItemSimilarity:
    def test_get_similar_to_returns_dataframe(self, fitted_rec):
        result = fitted_rec.get_similar_to("Butter Chicken", top_n=5)
        assert isinstance(result, pd.DataFrame)
        assert len(result) <= 5

    def test_get_similar_excludes_query_item(self, fitted_rec):
        result = fitted_rec.get_similar_to("Butter Chicken", top_n=5)
        assert "Butter Chicken" not in result["name"].values

    def test_get_similar_unknown_item_raises(self, fitted_rec):
        with pytest.raises(ValueError):
            fitted_rec.get_similar_to("Unicorn Steak")


class TestDataGenerator:
    def test_generate_dataset_creates_file(self, tmp_path):
        path = str(tmp_path / "test_foods.csv")
        df = generate_dataset(path)
        assert os.path.exists(path)
        assert len(df) == len(FOODS)

    def test_generated_df_has_required_columns(self, tmp_path):
        path = str(tmp_path / "test_foods2.csv")
        df = generate_dataset(path)
        required = {"name","cuisine","dietary_tags","calories","protein","carbs","fat"}
        assert required.issubset(set(df.columns))
