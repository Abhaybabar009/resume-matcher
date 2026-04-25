# Interview Preparation Guide 🎤

This document helps you prepare to talk about your Resume-Job Matching System in a technical interview or portfolio review.

## ⏱️ The 1-Minute Pitch (Tell me about your project)
**"I built an end-to-end Applicant Tracking System (ATS) simulator that automatically ranks resumes against job descriptions. Because recruiters get thousands of resumes, I wanted to solve the problem of manual screening. The system takes a job description and a dataset of resumes, cleans the text using NLTK, and computes similarity scores. I implemented two approaches to compare them: a basic TF-IDF model for keyword matching, and an advanced Sentence Transformer model that uses deep learning to understand semantic context. Finally, I wrapped the logic in a Streamlit web app so non-technical users can interact with it."**

---

## 🧠 Top 10 Interview Questions & Answers

### 1. Why did you choose TF-IDF over just counting matching words?
**Answer:** Simple word counting (Bag of Words) gives equal weight to all words. This means common words (if not fully removed) or generic terms might dominate. TF-IDF (Term Frequency-Inverse Document Frequency) solves this by penalizing words that appear in *every* resume (like "teamwork" or "hardworking") and rewarding rare, highly specific words that appear heavily in a specific document (like "Kubernetes" or "PyTorch").

### 2. What is the limitation of TF-IDF, and how did you solve it?
**Answer:** TF-IDF only looks at exact word matches. If the job description says "Machine Learning" and the resume says "Deep Learning" or "AI", TF-IDF might score them poorly because the exact words don't match. I solved this by implementing a **Sentence Transformer** model (like `all-MiniLM-L6-v2`), which converts text into dense vector embeddings. These embeddings capture the *meaning* of the text, so "Machine Learning" and "AI" are recognized as being highly related.

### 3. How do you clean the text before processing?
**Answer:** Real-world text data is messy. I implemented a preprocessing pipeline that:
1. Converts all text to lowercase to standardize it.
2. Removes punctuation and special characters using regular expressions.
3. Removes "stopwords" (like 'and', 'the', 'is') using the NLTK library because they add noise to the TF-IDF model.
*(Note: Sentence Transformers usually don't need stopword removal as they use context, but it's crucial for TF-IDF).*

### 4. What is Cosine Similarity and why did you use it instead of Euclidean distance?
**Answer:** Cosine similarity measures the angle between two vectors (in this case, the vector for the job description and the vector for the resume). 
- If the angle is 0, they are perfectly similar (score = 1).
- If the angle is 90 degrees, they share no similarities (score = 0).
I chose it over Euclidean distance because Cosine Similarity is independent of document length. A very long resume and a short job description can still have a high cosine similarity if they discuss the same topics, whereas Euclidean distance would penalize them for being different lengths.

### 5. Why did you use Streamlit for the frontend?
**Answer:** As an ML engineer, my goal was to quickly build an interactive prototype to showcase the NLP models. Streamlit is perfect for this because it allows me to build a responsive, data-driven web interface entirely in Python without needing to write separate React/HTML/CSS code.

### 6. How would you scale this system if you had 1 million resumes?
**Answer:** 
1. **Pre-compute embeddings:** Running a Sentence Transformer on 1 million resumes every time a user searches is too slow. I would pre-calculate the embeddings for all resumes and store them in a **Vector Database** like Pinecone, Milvus, or FAISS.
2. **Approximate Nearest Neighbors (ANN):** Instead of calculating cosine similarity against *all* 1 million resumes, vector databases use ANN to return the top results in milliseconds.

### 7. How do you evaluate if your model is actually working?
**Answer:** In an unsupervised ranking task like this, there isn't a simple "accuracy" metric. I would evaluate it by:
- **Manual Sanity Checks:** Looking at the top 5 ranked resumes to see if they make logical sense for a given job description.
- **Precision@K:** Having a human expert label whether the top K (e.g., top 10) resumes recommended by the model were actually a good fit.

### 8. What biases might exist in your system?
**Answer:** ML models learn from data. If the embeddings were trained on data that associates certain hobbies, names, or writing styles with success, it might unfairly rank candidates. Furthermore, the model ranks based on text match; a candidate might be amazing but poor at writing resumes, while an underqualified candidate might just heavily stuff their resume with keywords.

### 9. Can you explain the difference between `fit()` and `transform()` in Scikit-Learn?
**Answer:** 
- `fit()` calculates the necessary parameters (like the vocabulary and document frequencies for TF-IDF). 
- `transform()` applies those parameters to convert text into vectors.
- In my project, I fit the TF-IDF vectorizer on the combined corpus (Job Description + Resumes) so it learns the entire vocabulary, and then I transform both independently to get their vectors.

### 10. How would you handle a user uploading an actual PDF instead of a CSV?
**Answer:** I would extend the preprocessing pipeline using a library like `PyPDF2` or `pdfplumber`. When a user uploads a PDF, the backend would extract the raw text from the document, pass it to my `clean_text()` function, and then generate the embedding to compare against the job description.
