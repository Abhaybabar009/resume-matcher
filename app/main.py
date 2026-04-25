import sys
import os
import streamlit as st
import pandas as pd

# Add the parent directory to sys.path so we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.matcher import rank_resumes

st.set_page_config(page_title="Resume-Job Matcher", page_icon="📄", layout="wide")

st.title("📄 Resume-Job Matching System")
st.markdown("""
Welcome to the AI-powered Resume Matcher! 
Upload a CSV of resumes or use the default dataset, enter a job description, and our NLP models will rank the best candidates.
""")

# Sidebar for configuration
st.sidebar.header("Configuration")
model_choice = st.sidebar.selectbox("Select NLP Model", ["TF-IDF", "Sentence Transformers"])
st.sidebar.markdown("""
**Model Differences:**
- **TF-IDF**: Basic keyword-based matching. Fast but misses semantic meaning.
- **Sentence Transformers**: Advanced deep learning model. Understands context and meaning.
""")

# File Upload or Default Data
st.subheader("1. Upload Resumes Data")
uploaded_file = st.file_uploader("Upload a CSV file with 'ID', 'Category', and 'Resume' columns", type=["csv"])

@st.cache_data
def load_default_data():
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'sample_resumes.csv')
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return pd.DataFrame()

if uploaded_file is not None:
    df_resumes = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully!")
else:
    df_resumes = load_default_data()
    if not df_resumes.empty:
        st.info("Using default sample dataset (`data/sample_resumes.csv`).")
    else:
        st.warning("No dataset found. Please upload a CSV file.")

with st.expander("Preview Dataset"):
    st.dataframe(df_resumes.head())

# Job Description Input
st.subheader("2. Enter Job Description")
job_desc_input = st.text_area("Paste the job description here:", height=200, 
                              placeholder="e.g., We are looking for a Software Engineer with experience in Python, NLP, and building APIs...")

# Match Button
if st.button("Rank Resumes", type="primary"):
    if not job_desc_input.strip():
        st.error("Please enter a job description.")
    elif df_resumes.empty:
        st.error("Dataset is empty. Please upload a valid CSV.")
    else:
        with st.spinner(f"Ranking resumes using {model_choice}..."):
            try:
                # Run the matching logic
                results = rank_resumes(job_desc_input, df_resumes, method=model_choice)
                
                st.subheader("🏆 Top Ranked Candidates")
                
                # Display the top 5 results nicely
                top_results = results.head(5)
                for index, row in top_results.iterrows():
                    st.markdown(f"### Rank {index + 1}: Candidate ID {row['ID']} - {row['Category']}")
                    st.markdown(f"**Similarity Score:** `{row['Similarity (%)']}`")
                    with st.expander("View Resume Extract"):
                        st.write(row['Resume'][:500] + "..." if len(row['Resume']) > 500 else row['Resume'])
                    st.divider()
                
                # Show full table
                st.subheader("Full Ranked List")
                display_df = results[['ID', 'Category', 'Similarity (%)', 'Similarity Score', 'Resume']]
                st.dataframe(display_df)
                
            except Exception as e:
                st.error(f"An error occurred during matching: {str(e)}")
