"""
main.py  ──  Career Recommendation System  (Streamlit)  ── UPGRADED VERSION
Run with:  streamlit run main.py

CHANGES FROM ORIGINAL:
  • Imports build_career_embeddings instead of build_vectorizer (SBERT upgrade)
  • Passes career_embeddings instead of career_matrix to recommend_careers
  • Added skill_similarity_heatmap chart (new SBERT-powered visualization)
  • Shows partial skill matches (new semantic gap feature)
  • Footer updated to reflect SBERT technology
"""

import streamlit as st
import pandas as pd
import sys, os

sys.path.insert(0, os.path.dirname(__file__))

# ── UPGRADED IMPORTS ──────────────────────────────────────────────────────────
# OLD: from career_model import load_dataset, build_vectorizer, recommend_careers
# NEW: build_career_embeddings replaces build_vectorizer (SBERT instead of TF-IDF)
from career_model import load_dataset, build_career_embeddings, recommend_careers
from skill_gap import bulk_gap_analysis
from visualizations import (
    bar_chart_match_scores,
    radar_chart_skill_coverage,
    pie_chart_skill_distribution,
    skill_gap_stacked_bar,
    salary_growth_scatter,
    skill_similarity_heatmap,   # NEW chart powered by SBERT similarity scores
)

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Career Compass AI",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CSS (unchanged from original) ───────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d0f1a;
    color: #e2e8f0;
}
.main { background-color: #0d0f1a; }

h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #48CAE4, #F72585);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.25rem;
}
.hero-sub {
    text-align: center;
    color: #94a3b8;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}
.card {
    background: linear-gradient(135deg, #1e2235, #151827);
    border: 1px solid #2d3354;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.career-card {
    background: linear-gradient(135deg, #1a1f35, #111523);
    border: 1px solid #6C63FF44;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.75rem;
    border-left: 4px solid #6C63FF;
}
.score-badge {
    display: inline-block;
    background: linear-gradient(90deg, #6C63FF, #F72585);
    color: white;
    border-radius: 20px;
    padding: 3px 14px;
    font-weight: 700;
    font-size: 1.1rem;
}
.skill-pill-have {
    display: inline-block;
    background: #1e3a2f;
    border: 1px solid #2EC4B6;
    color: #2EC4B6;
    border-radius: 12px;
    padding: 2px 10px;
    margin: 2px;
    font-size: 0.82rem;
}
.skill-pill-partial {
    display: inline-block;
    background: #2e2a1a;
    border: 1px solid #FF9F1C;
    color: #FF9F1C;
    border-radius: 12px;
    padding: 2px 10px;
    margin: 2px;
    font-size: 0.82rem;
}
.skill-pill-miss {
    display: inline-block;
    background: #2e1a1a;
    border: 1px solid #E71D36;
    color: #E71D36;
    border-radius: 12px;
    padding: 2px 10px;
    margin: 2px;
    font-size: 0.82rem;
}
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 1.5rem 0 0.75rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid #6C63FF44;
}
.resource-link {
    color: #48CAE4;
    text-decoration: none;
}
.resource-link:hover { text-decoration: underline; }

.tech-badge {
    display: inline-block;
    background: linear-gradient(90deg, #6C63FF22, #48CAE422);
    border: 1px solid #6C63FF66;
    color: #a5b4fc;
    border-radius: 8px;
    padding: 3px 10px;
    margin: 2px;
    font-size: 0.78rem;
    font-family: 'Space Grotesk', sans-serif;
}
</style>
""", unsafe_allow_html=True)

# ─── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🧭 Career Compass AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Powered by <strong>Sentence-BERT Semantic Embeddings</strong> '
    '— understands meaning, not just keywords</div>',
    unsafe_allow_html=True
)

# ─── Load data and build SBERT embeddings (cached) ────────────────────────────
# UPGRADE: @st.cache_resource caches the SBERT model and embeddings across
# all user sessions so it only runs once. This is critical for performance.
# OLD: build_vectorizer() was called here — now replaced with build_career_embeddings()

@st.cache_resource(show_spinner="🧠 Loading Sentence-BERT model (first run only)…")
def load_model_and_embeddings():
    """
    Cache the SBERT model + career embeddings at startup.
    SBERT model loads in ~3s on first run, then cached for all subsequent users.
    Career embeddings (30 careers × 384 dims) computed once and reused.
    """
    df = load_dataset()
    embeddings = build_career_embeddings(df)
    return df, embeddings

df, career_embeddings = load_model_and_embeddings()

# ─── Sidebar options ──────────────────────────────────────────────────────────
ALL_TECH_SKILLS = sorted(set(
    skill.strip()
    for _, row in df.iterrows()
    for skill in str(row["technical_skills"]).split(",")
    if skill.strip()
))
ALL_SOFT_SKILLS = sorted(set(
    skill.strip()
    for _, row in df.iterrows()
    for skill in str(row["soft_skills"]).split(",")
    if skill.strip()
))
ALL_INDUSTRIES = sorted(df["industry"].dropna().unique().tolist())
EDU_LEVELS = ["High School", "Associate's", "Bachelor's", "Master's", "PhD"]
PERSONALITY_TYPES = ["Analytical", "Creative", "Leader", "Helper", "Organiser", "Entrepreneur"]

# ─── Input Form ───────────────────────────────────────────────────────────────
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📝 Tell Us About Yourself</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        technical_skills = st.multiselect(
            "🔧 Technical Skills",
            options=ALL_TECH_SKILLS,
            placeholder="Select or type skills...",
            help="Choose all the technical skills you currently possess."
        )
        custom_tech = st.text_input(
            "➕ Add custom technical skills (comma-separated)",
            placeholder="e.g. fastapi, rust, terraform",
        )
        education = st.selectbox("🎓 Highest Education Level", EDU_LEVELS, index=2)
        personality = st.selectbox(
            "🧠 Personality Type (optional)", [""] + PERSONALITY_TYPES
        )

    with col2:
        soft_skills = st.multiselect(
            "💬 Soft Skills",
            options=ALL_SOFT_SKILLS,
            placeholder="Select soft skills...",
        )
        interests = st.text_input(
            "💡 Interests & Passions (comma-separated)",
            placeholder="e.g. data analysis, building apps, helping people",
        )
        industries = st.multiselect(
            "🏢 Preferred Industries",
            options=ALL_INDUSTRIES,
            placeholder="Select industries...",
        )

    st.markdown('</div>', unsafe_allow_html=True)

    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        submit = st.button("🚀 Find My Career Paths", use_container_width=True)

# ─── Results ──────────────────────────────────────────────────────────────────
if submit:
    all_tech = list(technical_skills)
    if custom_tech:
        all_tech += [s.strip() for s in custom_tech.split(",") if s.strip()]
    all_soft = list(soft_skills)
    interest_list = [i.strip() for i in interests.split(",") if i.strip()]
    all_user_skills = all_tech + all_soft

    if not all_user_skills and not interest_list:
        st.warning("⚠️ Please enter at least a few skills or interests before submitting.")
        st.stop()

    with st.spinner("🔍 Running Sentence-BERT semantic analysis…"):
        # UPGRADE: pass career_embeddings (SBERT) instead of career_matrix (TF-IDF)
        top_careers = recommend_careers(
            user_skills=all_user_skills,
            user_interests=interest_list,
            education_level=education,
            preferred_industries=industries,
            personality_type=personality,
            top_n=5,
            df=df,
            career_embeddings=career_embeddings,   # ← SBERT embeddings
        )
        gap_results = bulk_gap_analysis(all_user_skills, top_careers)

    st.success("✅ Semantic analysis complete! Here are your personalised recommendations.")

    # ── Top Career Cards ──────────────────────────────────────────────────────
    st.markdown('<div class="section-title">🏆 Top 5 Career Recommendations</div>', unsafe_allow_html=True)

    medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
    for i, (_, row) in enumerate(top_careers.iterrows()):
        st.markdown(f"""
        <div class="career-card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:1.15rem; font-weight:700; font-family:'Space Grotesk',sans-serif;">
                    {medal[i]} {row['career_name']}
                </span>
                <span class="score-badge">{row['match_score']}% Match</span>
            </div>
            <div style="color:#94a3b8; font-size:0.88rem; margin-top:0.4rem;">
                🏢 {row['industry']} &nbsp;|&nbsp;
                🎓 {row['education_level']} &nbsp;|&nbsp;
                💰 ${int(row['avg_salary_usd']):,} / yr &nbsp;|&nbsp;
                📈 {row['growth_rate_percent']}% growth
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">📊 Visual Analytics</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(bar_chart_match_scores(top_careers), use_container_width=True)
    with col_b:
        st.plotly_chart(salary_growth_scatter(top_careers), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(radar_chart_skill_coverage(gap_results), use_container_width=True)
    with col_d:
        st.plotly_chart(pie_chart_skill_distribution(all_user_skills, gap_results), use_container_width=True)

    st.plotly_chart(skill_gap_stacked_bar(gap_results), use_container_width=True)

    # NEW: Semantic similarity heatmap — only possible with SBERT
    st.markdown('<div class="section-title">🔥 Semantic Skill Similarity Heatmap <span style="font-size:0.8rem; color:#6C63FF; font-weight:400;">(New — SBERT powered)</span></div>', unsafe_allow_html=True)
    st.caption("Each cell shows the semantic cosine similarity between a required skill and your closest matching skill. This is only possible with SBERT — TF-IDF gives binary 0/1, SBERT gives nuanced 0→1 scores.")
    st.plotly_chart(skill_similarity_heatmap(gap_results), use_container_width=True)

    # ── Skill Gap Deep-Dive ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">🔍 Semantic Skill Gap Analysis</div>', unsafe_allow_html=True)

    for gap in gap_results:
        with st.expander(
            f"📂 {gap['career']}  — Tech {gap['coverage_technical_pct']}% | Soft {gap['coverage_soft_pct']}%"
        ):
            sub1, sub2 = st.columns(2)

            with sub1:
                st.markdown("**✅ Technical Skills (Strong Match):**")
                if gap["user_has_technical"]:
                    pills = " ".join([f'<span class="skill-pill-have">{s}</span>' for s in gap["user_has_technical"]])
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.info("None strongly matched yet.")

                # NEW: Show partial matches
                if gap.get("partially_matched_technical"):
                    st.markdown("**🔶 Technical Skills (Partial Match — related skill found):**")
                    pills = " ".join([f'<span class="skill-pill-partial">{s}</span>' for s in gap["partially_matched_technical"]])
                    st.markdown(pills, unsafe_allow_html=True)

                st.markdown("**❌ Missing Technical Skills:**")
                if gap["missing_technical"]:
                    pills = " ".join([f'<span class="skill-pill-miss">{s}</span>' for s in gap["missing_technical"]])
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.success("You have all required technical skills! 🎉")

            with sub2:
                st.markdown("**✅ Soft Skills (Strong Match):**")
                if gap["user_has_soft"]:
                    pills = " ".join([f'<span class="skill-pill-have">{s}</span>' for s in gap["user_has_soft"]])
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.info("None strongly matched yet.")

                if gap.get("partially_matched_soft"):
                    st.markdown("**🔶 Soft Skills (Partial Match):**")
                    pills = " ".join([f'<span class="skill-pill-partial">{s}</span>' for s in gap["partially_matched_soft"]])
                    st.markdown(pills, unsafe_allow_html=True)

                st.markdown("**❌ Missing Soft Skills:**")
                if gap["missing_soft"]:
                    pills = " ".join([f'<span class="skill-pill-miss">{s}</span>' for s in gap["missing_soft"]])
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.success("All soft skills covered! 🎉")

            if gap["resources"]:
                st.markdown("**📚 Recommended Learning Resources:**")
                for res in gap["resources"][:6]:
                    st.markdown(
                        f'• **{res["skill"]}** → <a class="resource-link" href="{res["url"]}" target="_blank">{res["name"]}</a>',
                        unsafe_allow_html=True
                    )

    # ── Chatbot hint ─────────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("💬 Ask the Career Advisor (AI Chatbot)"):
        st.info(
            "💡 Tip: Use a conversational AI like ChatGPT or Claude.ai with this prompt:\n\n"
            f"*'I am a {education} graduate interested in {', '.join(interest_list) or 'technology'}. "
            f"I know {', '.join(all_tech[:5]) or 'some programming skills'}. "
            f"My top career match is {top_careers.iloc[0]['career_name']} with a {top_careers.iloc[0]['match_score']}% semantic similarity score. "
            f"I am missing these skills: {', '.join(gap_results[0]['missing_technical'][:5])}. "
            f"What is the best roadmap to break into this career in 12 months?'*"
        )

else:
    # ── Welcome placeholder ───────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 3rem 0; color:#475569;">
        <div style="font-size:4rem;">🧭</div>
        <div style="font-size:1.2rem; margin-top:1rem; color:#64748b;">
            Fill in your profile above and click <strong style="color:#6C63FF;">Find My Career Paths</strong> to get started.
        </div>
        <div style="margin-top:0.75rem; font-size:0.9rem; color:#475569;">
            Powered by <strong style="color:#6C63FF;">Sentence-BERT Semantic Embeddings</strong> •
            Understands meaning, not just keywords •
            Developed by Laxman Mukhiya
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    for col, icon, title, desc in zip(
        [col1, col2, col3],
        ["🎯", "🔍", "📚"],
        ["Semantic Matching", "Skill Gap Analysis", "Learning Paths"],
        [
            "SBERT-powered career matching that understands meaning — 'ML' matches 'machine learning'",
            "Semantic gap analysis with partial matches — see how close you are to each skill",
            "Get curated course recommendations to bridge your specific skill gaps",
        ],
    ):
        with col:
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div style="font-size:2.2rem;">{icon}</div>
                <div style="font-weight:700; font-family:'Space Grotesk',sans-serif; margin:0.5rem 0;">{title}</div>
                <div style="color:#64748b; font-size:0.9rem;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
