import streamlit as st
import pdfplumber
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Resume ATS Pro",
    page_icon="📄",
    layout="wide"
)

# ---------------- CUSTOM BLACK UI THEME ----------------
st.markdown("""
<style>

html, body, [class*="css"] {
    background-color: #000000 !important;
    color: white !important;
}

.hero {
    background: linear-gradient(90deg, #061E29, #1D546D);
    padding: 35px;
    border-radius: 25px;
    text-align: center;
    margin-bottom: 40px;
    box-shadow: 0px 8px 30px rgba(0,0,0,0.8);
}

.hero h1 {
    font-size: 55px;
    font-weight: 900;
    color: white;
}

.hero p {
    font-size: 18px;
    opacity: 0.85;
    color: #F3F4F4;
}

textarea {
    border-radius: 15px !important;
    border: 2px solid #5F9598 !important;
    background-color: #F3F4F4 !important;
    color: black !important;
    font-size: 16px !important;
}

.stButton button {
    background: linear-gradient(90deg, #1D546D, #5F9598);
    color: white;
    font-size: 17px;
    font-weight: bold;
    border-radius: 15px;
    padding: 10px 25px;
    border: none;
    transition: 0.3s;
}

.stButton button:hover {
    transform: scale(1.06);
    box-shadow: 0px 6px 25px rgba(95,149,152,0.6);
}

.card {
    background: rgba(255,255,255,0.06);
    border-radius: 20px;
    padding: 25px;
    border: 1px solid #5F9598;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.7);
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HERO SECTION ----------------
st.markdown("""
<div class="hero">
    <h1>📄 AI Resume Screening ATS</h1>
    <p>Smart HR Dashboard for Resume Ranking, Match Score & Skill Gap Analysis</p>
</div>
""", unsafe_allow_html=True)


# ---------------- FUNCTIONS ----------------
def extract_text_from_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text


def rank_resumes(job_desc, resumes):
    documents = [job_desc] + resumes
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    return similarity_scores


# ---------------- JOB DESCRIPTION INPUT ----------------
st.markdown("## 📝 Job Description Input")

job_description = st.text_area(
    "Paste Job Description Here",
    height=180
)

# ---------------- RESUME UPLOAD ----------------
st.markdown("## 📂 Upload Candidate Resumes")

uploaded_files = st.file_uploader(
    "Upload Multiple Resumes (PDF only)",
    type=["pdf"],
    accept_multiple_files=True
)

# ---------------- ANALYZE BUTTON ----------------
if st.button("🚀 Run Resume Analysis"):

    if job_description.strip() == "":
        st.warning("⚠ Please enter Job Description first!")
        st.stop()

    if not uploaded_files:
        st.warning("⚠ Please upload at least 1 resume!")
        st.stop()

    st.success("✅ Processing resumes... Please wait")

    resume_texts = []
    resume_names = []

    for file in uploaded_files:
        resume_names.append(file.name)
        resume_texts.append(extract_text_from_pdf(file))

    scores = rank_resumes(job_description, resume_texts)

    # ---------------- RESULTS TABLE ----------------
    results = pd.DataFrame({
        "Candidate Resume": resume_names,
        "Match Score (%)": (scores * 100).round(2)
    })

    results = results.sort_values(by="Match Score (%)", ascending=False)

    st.markdown("## 📊 ATS Ranking Results")

    st.dataframe(results, use_container_width=True)

    # ---------------- HR DASHBOARD ----------------
    st.markdown("## 🧑‍💼 HR Dashboard")

    top_candidate = results.iloc[0]

    st.markdown(f"""
    <div class="card">
        <h2>🏆 Top Candidate</h2>
        <h3>{top_candidate['Candidate Resume']}</h3>
        <p><b>Match Score:</b> {top_candidate['Match Score (%)']}%</p>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- SKILL GAP ANALYSIS ----------------
    st.markdown("## 🔍 Skill Gap Suggestions")

    jd_words = set(job_description.lower().split())

    for i, resume in enumerate(resume_texts):
        resume_words = set(resume.lower().split())
        missing_skills = list(jd_words - resume_words)

        st.markdown(f"### 📌 {resume_names[i]}")

        if len(missing_skills) > 15:
            missing_skills = missing_skills[:15]

        st.write("✅ Missing Keywords:", ", ".join(missing_skills))

