import os
import requests
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Product Enrichment Dashboard",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal CSS — only enhance, never override text colours ──────────────────
st.markdown("""
<style>
/* Metric cards */
[data-testid="metric-container"] {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 12px;
    padding: 18px 22px;
}

/* Tab bar */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 6px 18px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #6366f1 !important;
    color: #fff !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    color: #fff !important;
}

/* Chat bubbles */
.chat-wrap   { margin-bottom: 10px; }
.chat-user   { text-align: right; }
.chat-lbl    { font-size: 10px; font-weight: 700; letter-spacing: .6px;
               text-transform: uppercase; opacity: .55; margin-bottom: 3px; }
.bubble-user {
    display: inline-block;
    background: #6366f1;
    color: #fff !important;
    padding: 9px 14px;
    border-radius: 14px 14px 3px 14px;
    font-size: 13px; line-height: 1.5;
    max-width: 90%; word-wrap: break-word;
}
.bubble-ai {
    display: inline-block;
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.2);
    padding: 9px 14px;
    border-radius: 14px 14px 14px 3px;
    font-size: 13px; line-height: 1.5;
    max-width: 90%; word-wrap: break-word;
}
.chat-area {
    max-height: 280px;
    overflow-y: auto;
    padding: 4px 2px 8px;
}
</style>
""", unsafe_allow_html=True)


# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
GROQ_MODEL = st.secrets["GROQ_MODEL"]
GROQ_URL = st.secrets["GROQ_URL"]

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_FILE = os.path.join(BASE_DIR, "data", "cleaned_products.csv")
RAW_FILE   = os.path.join(BASE_DIR, "data", "raw_products.csv")
DB_URL     = "sqlite:///" + os.path.join(BASE_DIR, "products.db")


# ── Load data (cached) ────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_data():
    df     = pd.read_csv(CLEAN_FILE)
    raw_df = pd.read_csv(RAW_FILE)
    engine = create_engine(DB_URL)
    df_db  = pd.read_sql("SELECT * FROM products", engine)
    return df, raw_df, df_db

df, raw_df, df_db = load_data()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛍️ Product Dashboard")
    st.divider()

    # ── Filters ───────────────────────────────────────────────────────────────
    st.markdown("### 🔍 Filters")

    all_cats = sorted(df["category"].unique())
    categories = st.multiselect("Category", options=all_cats, default=all_cats)

    all_brands = sorted(df["brand"].dropna().unique())
    brands = st.multiselect("Brand", options=all_brands, default=all_brands)

    st.divider()

    if st.button("🔄 Re-run Pipeline", use_container_width=True):
        with st.spinner("Running pipeline…"):
            os.system("cd .. && python src/data_pipeline.py")
        st.success("Pipeline complete!")

    st.divider()

    # ── AI Chatbot ────────────────────────────────────────────────────────────
    st.markdown("### 🤖 AI Assistant")
    st.caption("Ask about pricing, brands, categories, or data quality.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Chat history area
    if st.session_state.chat_history:
        parts = ['<div class="chat-area">']
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                parts.append(
                    '<div class="chat-wrap chat-user">'
                    '<div class="chat-lbl">You</div>'
                    f'<div class="bubble-user">{msg["content"]}</div>'
                    '</div>'
                )
            else:
                parts.append(
                    '<div class="chat-wrap">'
                    '<div class="chat-lbl">AI</div>'
                    f'<div class="bubble-ai">{msg["content"]}</div>'
                    '</div>'
                )
        parts.append('</div>')
        st.markdown("".join(parts), unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="bubble-ai">👋 Hi! Ask me anything about your product data.</div>',
            unsafe_allow_html=True,
        )

    st.write("")  # spacer

    user_input = st.text_input(
        "Message",
        placeholder="e.g. Which category has the highest avg price?",
        label_visibility="collapsed",
        key="chat_input",
    )

    col_send, col_clear = st.columns([3, 1])
    with col_send:
        send_clicked = st.button("Send ↑", use_container_width=True)
    with col_clear:
        if st.button("🗑️", use_container_width=True, help="Clear chat"):
            st.session_state.chat_history = []
            st.rerun()

    if send_clicked and user_input.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_input.strip()})
        with st.spinner("Thinking…"):
            try:
                resp = requests.post(
                    GROQ_URL,
                    headers={
                        "Authorization": f"Bearer {GROQ_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": GROQ_MODEL,
                        "max_tokens": 512,
                        "temperature": 0.7,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a concise product data assistant for an e-commerce "
                                    "enrichment dashboard. Help users understand pricing, brands, "
                                    "categories, and data quality. Keep answers short and actionable."
                                ),
                            }
                        ] + st.session_state.chat_history,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                answer = resp.json()["choices"][0]["message"]["content"]
            except requests.exceptions.Timeout:
                answer = "⚠️ Request timed out. Please try again."
            except requests.exceptions.HTTPError as e:
                answer = f"⚠️ API error {e.response.status_code}: {e.response.text[:200]}"
            except Exception as e:
                answer = f"⚠️ Unexpected error: {e}"

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()


# ── Apply filters ─────────────────────────────────────────────────────────────
filtered_df = df[df["category"].isin(categories) & df["brand"].isin(brands)]


# ── Header ────────────────────────────────────────────────────────────────────
st.title("🛍️ Product Data Enrichment & Standardization")
st.caption("Interactive dashboard for product data quality, insights & exploration")
st.divider()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Overview", "📈 Visualizations", "🔍 Data Tables"])

# shared Plotly theme — transparent background so it inherits the app theme
CHART = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="#dde2f0",
    title_font_size=15,
    margin=dict(t=40, b=20, l=10, r=10),
)
COLORS = px.colors.qualitative.Bold

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Products", f"{len(filtered_df):,}")
    c2.metric("Avg Price",      f"${filtered_df['price'].mean():.2f}")
    c3.metric("Avg Rating",     f"{filtered_df['rating'].mean():.1f} ⭐")
    c4.metric("Unique Brands",  filtered_df["brand"].nunique())

    st.divider()
    st.subheader("Sample Data (Top 10)")
    st.dataframe(filtered_df.head(10), use_container_width=True)

with tab2:
    col1, col2 = st.columns(2)

    with col1:
        fig_cat = px.pie(
            filtered_df, names="category",
            title="Category Distribution", hole=0.4,
            color_discrete_sequence=COLORS,
        )
        fig_cat.update_layout(**CHART)
        st.plotly_chart(fig_cat, use_container_width=True)

        brand_counts = filtered_df["brand"].value_counts().reset_index()
        fig_brand = px.bar(
            brand_counts, x="brand", y="count",
            title="Products by Brand",
            labels={"brand": "Brand", "count": "Count"},
            color="count",
            color_continuous_scale="Blues",
        )
        fig_brand.update_layout(**CHART, coloraxis_showscale=False)
        st.plotly_chart(fig_brand, use_container_width=True)

    with col2:
        fig_price = px.histogram(
            filtered_df, x="price", color="category",
            title="Price Distribution", nbins=30,
            color_discrete_sequence=COLORS,
        )
        fig_price.update_layout(**CHART)
        st.plotly_chart(fig_price, use_container_width=True)

        fig_scatter = px.scatter(
            filtered_df, x="price", y="rating",
            color="category", hover_data=["name"],
            title="Price vs Rating",
            color_discrete_sequence=COLORS,
        )
        fig_scatter.update_layout(**CHART)
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.subheader("Raw vs Cleaned Comparison (Top 5 each)")
    comparison = pd.concat([
        raw_df.head(5).assign(source="Raw"),
        filtered_df.head(5).assign(source="Cleaned"),
    ])
    st.dataframe(comparison, use_container_width=True)

    st.divider()
    st.subheader("Full Enriched Dataset")
    st.dataframe(filtered_df, use_container_width=True)

    st.divider()
    st.subheader("Standardization Logic")
    st.code(
        """\
# Key standardization steps:
df['category']       = df['category'].map(CATEGORY_MAP).fillna('Other')
df['price']          = pd.to_numeric(df['price'], errors='coerce').fillna(median_price)
df['price_category'] = pd.cut(df['price'], bins=[0, 100, 500, float('inf')],
                               labels=['Budget', 'Mid-range', 'Premium'])
""",
        language="python",
    )
