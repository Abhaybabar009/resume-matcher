from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np

class TFIDFModel:
    def __init__(self):
        """
        Initializes the TF-IDF vectorizer.
        """
        self.vectorizer = TfidfVectorizer()
        self.fitted = False

    def fit(self, corpus):
        """
        Fits the vectorizer on the entire corpus (job description + resumes).
        """
        self.vectorizer.fit(corpus)
        self.fitted = True

    def compute_similarity(self, job_desc, resumes):
        """
        Computes cosine similarity between the job description and a list of resumes.
        """
        if not self.fitted:
            # Fit on the combination of job_desc and resumes to ensure all vocabulary is captured
            self.fit([job_desc] + resumes)
        
        # Transform text into TF-IDF vectors
        job_vec = self.vectorizer.transform([job_desc])
        resume_vecs = self.vectorizer.transform(resumes)
        
        # Compute cosine similarity
        similarities = cosine_similarity(job_vec, resume_vecs).flatten()
        return similarities


class SemanticTransformerModel:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initializes the Sentence Transformer model.
        all-MiniLM-L6-v2 is a lightweight, fast, and effective model for semantic search.
        """
        self.model = SentenceTransformer(model_name)

    def compute_similarity(self, job_desc, resumes):
        """
        Computes cosine similarity between the job description and resumes using dense embeddings.
        """
        # Encode text into dense vectors
        # Sentence Transformers automatically handles tokenization
        job_embedding = self.model.encode([job_desc])
        resume_embeddings = self.model.encode(resumes)
        
        # Compute cosine similarity
        similarities = cosine_similarity(job_embedding, resume_embeddings).flatten()
        return similarities
