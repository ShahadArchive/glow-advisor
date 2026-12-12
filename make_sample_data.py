"""
Generate a SAMPLE products dataset for development and demos.

The columns match the Kaggle "Sephora Products and Skincare Reviews"
dataset (product_info.csv), so you can replace data/products.csv with the
real file without changing any code.

All brands and products here are fictional.
"""
import random
from pathlib import Path

import pandas as pd

random.seed(42)

BRANDS = [
    "Lumiere Lab", "Desert Rose", "Nakhla Beauty", "Velvet & Co",
    "Pure Dune", "Oud Glow", "Mira Skin", "Coral Bay",
]

# (primary, secondary, tertiary, product name templates, price range USD, typical ingredients)
CATALOG = [
    ("Skincare", "Moisturizers", "Moisturizers",
     ["Hydra Cloud Cream", "Barrier Repair Gel", "Daily Dew Lotion", "Ceramide Comfort Cream"],
     (18, 75), ["Hyaluronic Acid", "Ceramides", "Glycerin", "Squalane", "Niacinamide"]),
    ("Skincare", "Cleansers", "Face Wash & Cleansers",
     ["Gentle Foam Cleanser", "Clarifying Gel Wash", "Milky Cleansing Balm", "Rice Water Cleanser"],
     (12, 40), ["Salicylic Acid", "Glycerin", "Green Tea Extract", "Rice Extract", "Panthenol"]),
    ("Skincare", "Treatments", "Face Serums",
     ["Vitamin C Glow Serum", "Niacinamide 10% Serum", "Retinol Night Serum", "Peptide Firming Serum"],
     (22, 98), ["Vitamin C", "Niacinamide", "Retinol", "Peptides", "Hyaluronic Acid", "Zinc"]),
    ("Skincare", "Sunscreen", "Face Sunscreen",
     ["Invisible Shield SPF 50", "Mineral Day SPF 30", "Tinted Glow SPF 40"],
     (20, 48), ["Zinc Oxide", "Titanium Dioxide", "Niacinamide", "Vitamin E"]),
    ("Makeup", "Face", "Foundation",
     ["Skin Tint Foundation", "Matte Wear Foundation", "Luminous Silk Foundation"],
     (25, 68), ["Dimethicone", "Glycerin", "Hyaluronic Acid", "Silica"]),
    ("Makeup", "Lip", "Lipstick",
     ["Velvet Matte Lipstick", "Satin Bloom Lipstick", "Hydra Shine Lip"],
     (16, 42), ["Shea Butter", "Vitamin E", "Jojoba Oil", "Beeswax"]),
    ("Makeup", "Eye", "Mascara",
     ["Volume Lift Mascara", "Lash Length Mascara", "Waterproof Curl Mascara"],
     (14, 32), ["Beeswax", "Panthenol", "Carnauba Wax"]),
]

SKIN_TYPES = ["Dry Skin", "Oily Skin", "Combination Skin", "Normal Skin", "Sensitive Skin"]
EXTRA_HIGHLIGHTS = ["Vegan", "Fragrance Free", "Clean at Sephora", "Long-wearing", "Hydrating", "Oil Free"]

rows = []
pid = 1000
for primary, secondary, tertiary, names, (lo, hi), ingredients in CATALOG:
    for name in names:
        for brand in random.sample(BRANDS, k=random.randint(4, 7)):
            price = round(random.uniform(lo, hi), 0)
            # Mild positive link between price and rating, plus noise
            rating = min(5.0, max(2.8, random.gauss(3.6 + (price - lo) / (hi - lo) * 0.6, 0.35)))
            reviews = int(random.choice([random.randint(2, 30), random.randint(30, 600), random.randint(600, 6000)]))
            highlights = [f"Good for: {s}" for s in random.sample(SKIN_TYPES, k=random.randint(1, 3))]
            highlights += random.sample(EXTRA_HIGHLIGHTS, k=random.randint(0, 2))
            rows.append({
                "product_id": f"P{pid}",
                "product_name": name,
                "brand_name": brand,
                "loves_count": int(reviews * random.uniform(8, 25)),
                "rating": round(rating, 4),
                "reviews": reviews,
                "price_usd": price,
                "primary_category": primary,
                "secondary_category": secondary,
                "tertiary_category": tertiary,
                "highlights": str(highlights),
                "ingredients": str(random.sample(ingredients, k=min(len(ingredients), random.randint(2, 4)))),
            })
            pid += 1

out = Path(__file__).parent / "data" / "sample_products.csv"
out.parent.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(f"Wrote {len(rows)} sample products to {out}")
