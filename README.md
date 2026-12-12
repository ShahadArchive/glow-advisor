# 💄 Glow Advisor: AI Agent for Beauty Product Recommendations

Glow Advisor is an AI agent that recommends skincare and makeup products by **analysing a product dataset by itself**. You ask a question in Arabic (or English), for example *"I have dry skin, I want a moisturizer under 150 SAR"*. Google Gemini then decides which data tools to call (search, product details, comparison or category analysis). The tools run locally with pandas, and the agent answers **using only products that exist in the data**. Every tool call is shown in the chat UI, so you can see exactly how the agent reached its answer.

Built with **Python · pandas · Google Gemini API (function calling, free tier) · Streamlit**. It is 100% free to run.

> وكيل ذكي يقترح منتجات العناية والمكياج: يفهم سؤالك بالعربي، يقرر بنفسه أي أداة يستخدم، يشغّلها على البيانات، ثم يجاوب بناءً على النتائج فقط.

![Glow Advisor screenshot](docs/screenshot.png)
<!-- TODO: add a screenshot of the app at docs/screenshot.png -->

---

## How it works

```
User question (Arabic)
        │
        ▼
   Gemini (LLM)  ── decides which tool to call ──►  Python tools (pandas)
        ▲                                                 │
        └────────────── tool results (JSON) ◄─────────────┘
        │
        ▼
   Final answer: only products that exist in the data
```

1. **The agent loop** (`agent.py`) sends the conversation and the tool descriptions to Gemini.
2. If Gemini asks for a tool, the agent runs it locally and sends the result back.
3. This repeats until Gemini writes a final answer, with a maximum of 6 steps.
4. The model never sees the whole dataset, only small JSON results from the tools.

| Tool | What it does |
|---|---|
| `search_products` | Filter by category, skin type, budget (SAR), rating and review count; sort by weighted rating, price or popularity |
| `get_product_details` | Ingredients, highlights, price and reviews for one product |
| `compare_products` | Side-by-side comparison of 2–5 products |
| `category_insights` | Price range, average rating, top brands, and the price ↔ rating correlation |

### Data-analysis details
- **Weighted (Bayesian) rating**: a 5.0★ product with 3 reviews doesn't outrank a 4.6★ product with 3,000 reviews. Ratings are pulled toward the global average until a product has enough reviews.
- **Price ↔ rating correlation** per category answers the question "are expensive products actually better?"
- Prices are converted to **Saudi riyals** (1 USD = 3.75 SAR).
- **Robust errors**: tool errors go back to the model so it can recover. API errors (rate limits, wrong key, busy servers) are shown as short, friendly messages.

---

## Setup (Windows / PowerShell)

**1. Clone the project and create a virtual environment**

```powershell
git clone https://github.com/<your-username>/beauty-agent.git
cd beauty-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**2. Get a free Gemini API key** at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). No credit card is needed.

**3. Run the app**

```powershell
streamlit run app.py
```

Paste your key into the sidebar field. It is a password field and the key is never saved to disk. If you'd rather not paste it every time, set it as an environment variable for the current terminal only:

```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

**4. Run the offline tests.** These need no API key, because Gemini is replaced by a fake client.

```powershell
pytest -q tests
```

> 🔒 Never commit your API key. `.env`, `.streamlit/secrets.toml` and `.venv/` are already in `.gitignore`.

---

## Data

`data/products.csv` is `product_info.csv` from the Kaggle dataset **[Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)** by Nady Inky: about 8,500 products scraped from Sephora's US online store in March 2023, licensed **CC BY 4.0**. Prices are in USD and converted to SAR in the app.

`data/sample_products.csv` is a small sample with fictional brands (made by `make_sample_data.py`), used only by the offline tests.

## Project structure

```
app.py               Streamlit chat UI (Arabic, right-to-left)
agent.py             Agent loop (Gemini ↔ tools) and friendly error messages
tools.py             Data loading, cleaning and the 4 tools
make_sample_data.py  Generates the small test dataset
tests/               Offline tests with a fake Gemini client
```

## Skills demonstrated

- **AI agents**: a tool-using agent loop with a step limit and a visible reasoning trace
- **LLM function calling**: JSON-schema tool definitions with Google Gemini (`google-genai` SDK)
- **Data analysis with pandas**: cleaning, filtering, group-by aggregation and correlation
- **Bayesian weighted rating**: fair ranking that accounts for review count
- **Streamlit**: an interactive chat app with an Arabic right-to-left layout, a data overview and file upload
- **Testing**: offline unit tests that use a fake LLM client, with no API cost

## Free tier notes
- The default model is `gemini-3.8-flash`. You can change it in the sidebar or with the `GEMINI_MODEL` environment variable.
- The free tier has per-minute and per-day request limits. If you hit one, wait a minute and retry.
- On the free tier, Google may use what you send to improve its products, so don't type personal information.

## Disclaimer
Recommendations are based on dataset ratings and are not medical or dermatological advice.
