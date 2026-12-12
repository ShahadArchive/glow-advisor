"""Offline tests: tools + agent loop with a fake Gemini client (no API key needed)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import BeautyAgent  # noqa: E402
from tools import load_products, run_tool  # noqa: E402

DF = load_products(Path(__file__).resolve().parent.parent / "data" / "sample_products.csv")


def test_search_filters():
    res = run_tool(DF, "search_products",
                   {"category": "Moisturizers", "skin_type": "Dry", "max_price_sar": 150})
    assert res["total_matches"] > 0
    for p in res["products"]:
        assert p["price_sar"] <= 150 and "Dry Skin" in p["good_for"]


def test_weighted_rating_penalises_few_reviews():
    few = DF[DF.reviews < 10].iloc[0]
    assert abs(few.weighted_rating - DF.rating.mean()) < abs(few.rating - DF.rating.mean()) + 1e-9


def test_insights_and_errors():
    assert run_tool(DF, "category_insights", {"category": "Foundation"})["products"] > 0
    assert "error" in run_tool(DF, "category_insights", {"category": "Perfume"})
    assert "error" in run_tool(DF, "nope", {})
    assert "error" in run_tool(DF, "search_products", {"bad_arg": 1})


class FakeClient:
    """Pretends to be Gemini: asks for one tool, then answers."""
    def __init__(self):
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config):
        from google.genai import types
        self.calls += 1
        if self.calls == 1:
            call = types.FunctionCall(id="c1", name="search_products",
                                      args={"category": "Face Sunscreen", "skin_type": "Oily"})
            content = types.Content(role="model", parts=[types.Part(function_call=call)])
            return NS(candidates=[NS(content=content)], function_calls=[call], text=None)
        last = contents[-1].parts[0].function_response
        assert last.name == "search_products" and last.id == "c1"
        content = types.Content(role="model", parts=[types.Part(text="هذي أفضل الخيارات")])
        return NS(candidates=[NS(content=content)], function_calls=None, text="هذي أفضل الخيارات")


def test_agent_loop():
    from agent import user_message
    answer, msgs, trace = BeautyAgent(DF, client=FakeClient()).run([user_message("واقي شمس لبشرة دهنية")])
    assert answer == "هذي أفضل الخيارات"
    assert trace[0]["tool"] == "search_products" and trace[0]["output"]["total_matches"] > 0
    assert [m.role for m in msgs] == ["user", "model", "user", "model"]


def test_blocked_response_does_not_crash():
    from agent import user_message

    class BlockedClient:
        models = None

        def generate_content(self, model, contents, config):
            return NS(candidates=None, function_calls=None, text=None)

    client = BlockedClient()
    client.models = client
    answer, msgs, _ = BeautyAgent(DF, client=client).run([user_message("hi")])
    assert answer and [m.role for m in msgs] == ["user", "model"]


def test_missing_category_is_json_safe():
    df = DF.copy()
    df.loc[0, "tertiary_category"] = None
    assert run_tool(df, "get_product_details", {"product_id": df.loc[0, "product_id"]})["category"] is None


def test_friendly_errors():
    from google.genai import errors
    from agent import friendly_error
    assert "انتظري" in friendly_error(errors.APIError(429, {"error": {"message": "quota"}}))


def test_app_loads():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=30)
    assert not at.exception
    assert at.title[0].value == "💄 Glow Advisor"


def test_server_key_is_not_sent_to_the_page(monkeypatch):
    """With a server key set, the page must not contain it (public deploy safety)."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("GEMINI_API_KEY", "secret-test-key-123")
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=30)
    assert not at.exception
    assert all(t.value != "secret-test-key-123" for t in at.text_input)


def test_real_sephora_data():
    """The real Kaggle file loads and the main searches return products."""
    real = Path(__file__).resolve().parent.parent / "data" / "products.csv"
    df = load_products(real)
    assert len(df) > 5000
    for skin in ["Dry", "Oily", "Combination", "Sensitive"]:
        res = run_tool(df, "search_products", {"category": "Moisturizers", "skin_type": skin})
        assert res["total_matches"] > 0, skin
        assert all(p["category"] == "Moisturizers" for p in res["products"])
    assert run_tool(df, "search_products", {"category": "Face Sunscreen", "skin_type": "Oily"})["total_matches"] > 0
