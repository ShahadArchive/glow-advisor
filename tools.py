"""
The agent's tools: plain pandas functions over the products table.

The model never sees the whole dataset. It decides WHICH tool to call and with
WHAT arguments; these functions run locally and return a small JSON result.
"""
import ast
import warnings

import pandas as pd

USD_TO_SAR = 3.75  # the riyal is pegged to the dollar

REQUIRED_COLUMNS = [
    "product_id", "product_name", "brand_name", "rating", "reviews",
    "price_usd", "primary_category", "secondary_category", "tertiary_category",
]


# ---------------------------------------------------------------- loading
def _parse_list(value):
    """Kaggle stores lists as strings like "['Vegan', 'Good for: Dry Skin']"."""
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        with warnings.catch_warnings():   # some ingredient texts contain stray backslashes
            warnings.simplefilter("ignore", SyntaxWarning)
            parsed = ast.literal_eval(value)
        return [str(x) for x in parsed] if isinstance(parsed, (list, tuple)) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [part.strip() for part in value.split(",") if part.strip()]


def load_products(source) -> pd.DataFrame:
    """Load and clean the products CSV (a path or an uploaded file)."""
    df = pd.read_csv(source)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    for col in ["highlights", "ingredients"]:
        df[col] = df[col].apply(_parse_list) if col in df.columns else [[] for _ in range(len(df))]
    if "loves_count" not in df.columns:
        df["loves_count"] = 0

    df = df.dropna(subset=["rating", "price_usd"]).copy()
    df["reviews"] = df["reviews"].fillna(0).astype(int)
    df["price_sar"] = (df["price_usd"] * USD_TO_SAR).round(0)

    # Weighted (Bayesian) rating: a 5.0 from 3 reviews should not beat a
    # 4.6 from 3,000 reviews. Products are pulled toward the global average
    # until they have enough reviews to speak for themselves.
    global_mean = df["rating"].mean()
    m = max(df["reviews"].median(), 1)
    v = df["reviews"]
    df["weighted_rating"] = ((v / (v + m)) * df["rating"] + (m / (v + m)) * global_mean).round(3)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- helpers
def _contains(series: pd.Series, text: str) -> pd.Series:
    return series.fillna("").astype(str).str.contains(text, case=False, regex=False)


def _summary(row) -> dict:
    return {
        "product_id": row["product_id"],
        "name": row["product_name"],
        "brand": row["brand_name"],
        # The real Kaggle data has empty categories; NaN is not valid JSON for the API.
        "category": row["tertiary_category"] if pd.notna(row["tertiary_category"]) else None,
        "price_sar": float(row["price_sar"]),
        "rating": round(float(row["rating"]), 2),
        "reviews": int(row["reviews"]),
        "weighted_rating": float(row["weighted_rating"]),
        "good_for": [h.replace("Good for: ", "") for h in row["highlights"]
                     if h.startswith(("Good for:", "Best for"))],
    }


# ---------------------------------------------------------------- tools
def _category_mask(df, category):
    """Prefer an exact category name (Moisturizers -> face moisturizers, not hand creams),
    from the most specific level up; fall back to a partial match."""
    for col in ["tertiary_category", "secondary_category", "primary_category"]:
        exact = df[col].fillna("").str.lower() == category.lower()
        if exact.any():
            return exact
    return (_contains(df["primary_category"], category)
            | _contains(df["secondary_category"], category)
            | _contains(df["tertiary_category"], category))


# Words that mark a skin type in the "highlights" tags, e.g. "Best for Oily, Combo, Normal Skin"
# or "Good for: Dryness" (real Sephora data) and "Good for: Dry Skin" (sample data).
SKIN_WORDS = {"dry": ["dry"], "oily": ["oily", "oil free"], "combination": ["combo", "combination"],
              "normal": ["normal"], "sensitive": ["sensitive", "hypoallergenic", "fragrance free"]}


def _fits_skin(highlights, skin_type):
    words = SKIN_WORDS.get(skin_type.lower().replace(" skin", "").strip(), [skin_type.lower()])
    for h in highlights:
        low = h.lower()
        tagged = low.startswith(("good for:", "best for")) or low in ("oil free", "hypoallergenic", "fragrance free")
        if tagged and any(w in low for w in words):
            return True
    return False


def search_products(df, query=None, category=None, skin_type=None, max_price_sar=None,
                    min_rating=None, min_reviews=None, sort_by="best", limit=5):
    result = df
    if category:
        result = result[_category_mask(result, category)]
    if query:
        text = (result["product_name"] + " " + result["brand_name"] + " "
                + result["ingredients"].apply(" ".join))
        result = result[_contains(text, query)]
    if skin_type:
        result = result[result["highlights"].apply(lambda hs: _fits_skin(hs, skin_type))]
    if max_price_sar is not None:
        result = result[result["price_sar"] <= float(max_price_sar)]
    if min_rating is not None:
        result = result[result["rating"] >= float(min_rating)]
    if min_reviews is not None:
        result = result[result["reviews"] >= int(min_reviews)]

    sort_map = {
        "best": ("weighted_rating", False),
        "price_low": ("price_sar", True),
        "price_high": ("price_sar", False),
        "popular": ("loves_count", False),
    }
    col, ascending = sort_map.get(sort_by, sort_map["best"])
    result = result.sort_values(col, ascending=ascending)
    limit = max(1, min(int(limit), 10))
    return {
        "total_matches": int(len(result)),
        "products": [_summary(r) for _, r in result.head(limit).iterrows()],
    }


def get_product_details(df, product_id):
    match = df[df["product_id"].astype(str) == str(product_id)]
    if match.empty:
        return {"error": f"No product with id {product_id}"}
    row = match.iloc[0]
    details = _summary(row)
    details.update({
        "price_usd": float(row["price_usd"]),
        "loves_count": int(row["loves_count"]),
        "highlights": row["highlights"],
        "ingredients": row["ingredients"],
    })
    return details


def compare_products(df, product_ids):
    return {"comparison": [get_product_details(df, pid) for pid in product_ids[:5]]}


def category_insights(df, category):
    sub = df[_category_mask(df, category)]
    if sub.empty:
        return {"error": f"No products in category '{category}'",
                "available_categories": sorted(df["tertiary_category"].dropna().unique().tolist())}

    brands = (sub.groupby("brand_name")
                 .agg(products=("product_id", "count"),
                      avg_rating=("rating", "mean"),
                      avg_price_sar=("price_sar", "mean"))
                 .round(2))
    # Brands with several products in the category say more than a single 5-star item.
    if (brands["products"] >= 3).sum() >= 3:
        brands = brands[brands["products"] >= 3]
    brands = brands.sort_values("avg_rating", ascending=False)
    corr = sub["price_sar"].corr(sub["rating"]) if len(sub) > 2 else None
    return {
        "category": category,
        "products": int(len(sub)),
        "price_sar": {"min": float(sub["price_sar"].min()),
                      "median": float(sub["price_sar"].median()),
                      "max": float(sub["price_sar"].max())},
        "avg_rating": round(float(sub["rating"].mean()), 2),
        "price_rating_correlation": None if corr is None or pd.isna(corr) else round(float(corr), 2),
        "brands_by_rating": brands.head(5).reset_index().to_dict(orient="records"),
    }


# ---------------------------------------------------------------- schemas
TOOL_SCHEMAS = [
    {
        "name": "search_products",
        "description": ("Search the beauty products table with filters. Use English category "
                        "and skin-type words (e.g. 'Moisturizers', 'Dry Skin'). Returns the top matches."),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Free text matched against product name, brand and ingredients, e.g. 'Niacinamide'."},
                "category": {"type": "string", "description": "e.g. Skincare, Makeup, Moisturizers, Face Serums, Face Sunscreen, Foundation, Lipstick, Mascara, Cleansers."},
                "skin_type": {"type": "string", "description": "One of: Dry, Oily, Combination, Normal, Sensitive."},
                "max_price_sar": {"type": "number", "description": "Maximum price in Saudi riyals."},
                "min_rating": {"type": "number", "description": "Minimum average star rating (1-5)."},
                "min_reviews": {"type": "integer", "description": "Minimum number of reviews, to avoid products rated by very few people."},
                "sort_by": {"type": "string", "enum": ["best", "price_low", "price_high", "popular"],
                            "description": "'best' = weighted rating that accounts for review count."},
                "limit": {"type": "integer", "description": "How many products to return (1-10). Default 5."},
            },
        },
    },
    {
        "name": "get_product_details",
        "description": "Get full details (ingredients, highlights, price, reviews) for one product.",
        "input_schema": {
            "type": "object",
            "properties": {"product_id": {"type": "string"}},
            "required": ["product_id"],
        },
    },
    {
        "name": "compare_products",
        "description": "Compare 2 to 5 products side by side.",
        "input_schema": {
            "type": "object",
            "properties": {"product_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["product_ids"],
        },
    },
    {
        "name": "category_insights",
        "description": ("Analyse a category: price range, average rating, top brands, and whether "
                        "higher price correlates with higher rating."),
        "input_schema": {
            "type": "object",
            "properties": {"category": {"type": "string"}},
            "required": ["category"],
        },
    },
]

_TOOLS = {
    "search_products": search_products,
    "get_product_details": get_product_details,
    "compare_products": compare_products,
    "category_insights": category_insights,
}


def run_tool(df, name, tool_input):
    """Run a tool by name. Errors are returned to the model, not raised, so it can recover."""
    func = _TOOLS.get(name)
    if func is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return func(df, **(tool_input or {}))
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
