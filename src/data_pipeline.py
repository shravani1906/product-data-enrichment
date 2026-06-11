import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import os
import requests
import json

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, 'data')
RAW_FILE  = os.path.join(DATA_DIR, 'raw_products.csv')
CLEAN_FILE = os.path.join(DATA_DIR, 'cleaned_products.csv')
DB_URL    = 'sqlite:///' + os.path.join(BASE_DIR, 'products.db')

# Groq API key — set in env or .env file: GROQ_API_KEY=gsk_...
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL   = "llama-3.3-70b-versatile"
GROQ_URL     = "https://api.groq.com/openai/v1/chat/completions"

# ── Category standardization map ──────────────────────────────────────────────
CATEGORY_MAP = {
    'electronics': 'Electronics',
    'elec': 'Electronics',
    'kitchen': 'Kitchen Appliances',
    'kitchen appliances': 'Kitchen Appliances',
    'footwear': 'Footwear',
    'clothing': 'Clothing',
    '': 'Other',
}


# ── Pipeline steps ────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(RAW_FILE)
    print(f"Loaded {len(df)} raw records")
    return df


def standardize_data(df):
    df = df.copy()

    # Clean string columns
    for col in ['name', 'category', 'brand', 'description']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # Standardize category
    df['category'] = df['category'].map(CATEGORY_MAP).fillna('Other')
    df['category'] = df['category'].str.title()

    # Brand cleaning
    df['brand'] = df['brand'].replace('', np.nan).str.title()
    df['brand'] = df['brand'].replace('Nan', np.nan)
    df['brand'] = df['brand'].fillna('Unknown')

    # Price normalization
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df['price'] = df['price'].fillna(df['price'].median())

    # Rating
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df['rating'] = df['rating'].fillna(round(df['rating'].mean(), 1))

    # Description
    df['description'] = df['description'].replace('nan', '')
    df['description'] = df['description'].fillna('Premium quality product with reliable performance.')

    # Derived columns
    df['price_category'] = pd.cut(
        df['price'],
        bins=[0, 100, 500, 1000, float('inf')],
        labels=['Budget', 'Mid-range', 'Premium', 'Luxury']
    )

    print("Data standardized and enriched.")
    return df


# ── Groq AI enrichment ────────────────────────────────────────────────────────

def _groq_complete(prompt: str, max_tokens: int = 800) -> str:
    """Send a single prompt to Groq and return the response text."""
    if not GROQ_API_KEY:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Export it as an environment variable or add it to your .env file.")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.4,
    }
    response = requests.post(GROQ_URL, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def enrich_descriptions_with_ai(df: pd.DataFrame, batch_size: int = 10) -> pd.DataFrame:
    """
    Use Groq to generate marketing descriptions for products that have none.
    Only rows where description is blank or the default placeholder are sent.
    """
    if not GROQ_API_KEY:
        print("⚠️  GROQ_API_KEY not set — skipping AI description enrichment.")
        return df

    placeholder = 'premium quality product with reliable performance.'
    mask = (df['description'].str.strip() == '') | \
           (df['description'].str.lower() == placeholder)

    targets = df[mask].copy()
    if targets.empty:
        print("✅  All products already have descriptions — skipping AI enrichment.")
        return df

    print(f"🤖  Enriching {len(targets)} product descriptions via Groq ({GROQ_MODEL})...")

    enriched = {}
    # Process in batches to minimize API round-trips
    for i in range(0, len(targets), batch_size):
        batch = targets.iloc[i: i + batch_size]
        product_list = "\n".join(
            f"- id={row['product_id']}, name={row['name']}, "
            f"category={row['category']}, brand={row['brand']}, price={row['price']}"
            for _, row in batch.iterrows()
        )
        prompt = (
            "You are a concise e-commerce copywriter.\n"
            "For each product below write a single-sentence marketing description "
            "(max 15 words, no quotes).\n"
            "Reply ONLY with valid JSON: {\"<id>\": \"<description>\", ...}\n\n"
            f"{product_list}"
        )
        try:
            raw = _groq_complete(prompt, max_tokens=400)
            # Strip markdown fences if model adds them
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            batch_result = json.loads(raw)
            enriched.update({str(k): v for k, v in batch_result.items()})
            print(f"   ✓ Batch {i // batch_size + 1} done ({len(batch_result)} descriptions)")
        except Exception as e:
            print(f"   ⚠️  Batch {i // batch_size + 1} failed: {e}")

    # Apply enriched descriptions back
    for idx, row in targets.iterrows():
        pid = str(int(row['product_id']))
        if pid in enriched:
            df.at[idx, 'description'] = enriched[pid].strip().capitalize()

    print(f"🎉  AI enrichment complete — {len(enriched)} descriptions updated.")
    return df


def generate_pipeline_summary(df: pd.DataFrame) -> str:
    """Ask Groq to write a short natural-language summary of the cleaned dataset."""
    if not GROQ_API_KEY:
        return ""

    stats = {
        "total_products": len(df),
        "categories": df['category'].value_counts().to_dict(),
        "brands": df['brand'].value_counts().head(5).to_dict(),
        "avg_price": round(df['price'].mean(), 2),
        "avg_rating": round(df['rating'].mean(), 2),
        "missing_descriptions": int((df['description'] == '').sum()),
    }
    prompt = (
        "You are a data analyst. Given these dataset statistics, write a 3-sentence "
        "executive summary suitable for a dashboard header. Be specific, use the numbers.\n\n"
        f"{json.dumps(stats, indent=2)}"
    )
    try:
        summary = _groq_complete(prompt, max_tokens=200)
        print("\n📋  AI Pipeline Summary:\n" + summary)
        return summary
    except Exception as e:
        print(f"⚠️  Could not generate AI summary: {e}")
        return ""


# ── Quality checks ────────────────────────────────────────────────────────────

def quality_checks(df):
    print("\n=== Data Quality Checks ===")
    print("Missing values:\n", df.isnull().sum())
    print(f"Duplicates : {df.duplicated().sum()}")
    print(f"Price range: ${df['price'].min():.2f} – ${df['price'].max():.2f}")
    print(f"Rating range: {df['rating'].min():.1f} – {df['rating'].max():.1f}")
    return df


# ── Save ──────────────────────────────────────────────────────────────────────

def save_data(df):
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False)
    engine = create_engine(DB_URL)
    df.to_sql('products', engine, if_exists='replace', index=False)
    print(f"\n💾  Saved cleaned data → {CLEAN_FILE}")
    print(f"💾  Saved to SQLite DB  → {DB_URL}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_data()
    df = standardize_data(df)
    df = enrich_descriptions_with_ai(df)       # ← NEW: Groq AI enrichment
    df = quality_checks(df)
    save_data(df)
    generate_pipeline_summary(df)              # ← NEW: AI executive summary
    print("\nPipeline completed successfully! ❤️")