# Resume-Job Matching System 📄💼

An end-to-end AI-powered system designed to automate resume screening by matching candidates against job descriptions using Natural Language Processing (NLP).

## 📌 Project Overview
In the real world, HR departments receive thousands of resumes for a single job opening. Manually reading each one is impossible. This project simulates an **Applicant Tracking System (ATS)**—a tool used by recruiters to automatically rank resumes based on relevance to a Job Description (JD). 

By using advanced NLP models (TF-IDF and Sentence Transformers), this system calculates a "Similarity Score" for each resume, immediately surfacing the most qualified candidates to the top.

## ✨ Features
- **Two NLP Models:** Choose between basic keyword-based matching (TF-IDF) or advanced semantic matching (Sentence Transformers).
- **Interactive UI:** A clean, responsive Streamlit web application.
- **Automated Preprocessing:** Handles tokenization, stopword removal, and punctuation cleaning.
- **Custom Dataset Support:** Upload your own CSV of resumes or use the default dataset provided.

## 🛠️ Tech Stack
- **Language:** Python
- **Data Manipulation:** pandas
- **NLP (Basic):** scikit-learn (TF-IDF), NLTK (Stopwords)
- **NLP (Advanced):** sentence-transformers (Hugging Face)
- **Frontend/UI:** Streamlit

## 📂 Project Structure
```text
resume-matcher/
├── data/
│   └── sample_resumes.csv       # Default resume dataset
├── src/
│   ├── __init__.py
│   ├── preprocessor.py          # Text cleaning, lowercasing, tokenization
│   ├── models.py                # TF-IDF and Sentence Transformer logic
│   └── matcher.py               # Core matching and ranking script
├── app/
│   └── main.py                  # Streamlit web application
├── requirements.txt             # Project dependencies
├── README.md                    # Project documentation
└── INTERVIEW_PREP.md            # Interview Q&A
```

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone <your-github-repo-url>
cd resume-matcher
```

### 2. Create a Virtual Environment (Recommended)
**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```
**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
Start the Streamlit web server:
```bash
streamlit run app/main.py
```
This will open the web app in your default browser at `http://localhost:8501`.

## 📊 Sample Input & Output
**Input Job Description:**
> "We are looking for a Software Engineer with experience in Python, NLP, and building APIs."

**Output Ranked Resumes:**
1. **Rank 1:** Candidate ID 6 (Data Science / ML) - Similarity: `68.5%`
2. **Rank 2:** Candidate ID 1 (Software Engineering) - Similarity: `45.2%`
3. **Rank 3:** Candidate ID 3 (Marketing) - Similarity: `12.1%`
*(Scores vary based on model choice: TF-IDF vs Sentence Transformers)*

## 📈 Evaluation & Limitations
### How to Evaluate
In industry, systems like this are evaluated using:
1. **Precision & Recall @ K**: Out of the top 10 resumes the model recommended, how many were actually a good fit?
2. **Human-in-the-loop validation**: Recruiters review the top 50 ranked resumes to ensure the model isn't biased.

### Limitations
- **TF-IDF**: Cannot understand context. "Python" and "PyTorch" are seen as entirely unrelated words.
- **Bias**: If the dataset or embeddings have built-in bias, the matching system might unfairly penalize candidates based on writing style rather than actual skills.

## 🌍 Deployment
You can deploy this project for free using **Streamlit Community Cloud**:
1. Push this entire project to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Click "New App".
4. Select your GitHub repository, set the branch to `main`, and set the **Main file path** to `app/main.py`.
5. Click "Deploy". Your app will be live and accessible via a public URL!

## 🔮 Future Improvements
To make this project even stronger for your portfolio, consider adding:
1. **Keyword Extraction:** Highlight exact matching skills (e.g., matching "Python" in the JD with "Python" in the resume).
2. **PDF Parsing:** Add `PyPDF2` or `pdfplumber` to allow users to upload actual `.pdf` resumes instead of a CSV.
3. **LLM Integration:** Use OpenAI's GPT API or local LLMs (Llama 3) to generate a short explanation of *why* the candidate is a good match.
