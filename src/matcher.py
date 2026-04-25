import pandas as pd
from src.preprocessor import clean_text
from src.models import TFIDFModel, SemanticTransformerModel

def rank_resumes(job_desc, df_resumes, method='TF-IDF'):
    """
    Ranks resumes based on their similarity to the job description.
    
    Args:
        job_desc (str): The job description.
        df_resumes (pd.DataFrame): DataFrame containing 'ID', 'Category', and 'Resume'.
        method (str): 'TF-IDF' or 'Sentence Transformers'.
        
    Returns:
        pd.DataFrame: A DataFrame sorted by similarity score.
    """
    if df_resumes.empty:
        return df_resumes

    # 1. Preprocess texts
    # We clean the job description and all resumes
    cleaned_job_desc = clean_text(job_desc)
    cleaned_resumes = df_resumes['Resume'].apply(clean_text).tolist()

    # 2. Select Model and Compute Similarity
    if method == 'TF-IDF':
        model = TFIDFModel()
        scores = model.compute_similarity(cleaned_job_desc, cleaned_resumes)
    elif method == 'Sentence Transformers':
        model = SemanticTransformerModel()
        # For Sentence Transformers, we can often pass the raw text as it handles its own
        # tokenization and understands context better than cleaned keywords.
        # But for fairness and simplicity, we can pass cleaned text, OR raw text. 
        # Using raw text for transformers is generally better practice to preserve semantic context.
        scores = model.compute_similarity(job_desc, df_resumes['Resume'].tolist())
    else:
        raise ValueError("Invalid method. Choose 'TF-IDF' or 'Sentence Transformers'")

    # 3. Create results DataFrame
    results_df = df_resumes.copy()
    results_df['Similarity Score'] = scores
    
    # 4. Sort by score in descending order
    results_df = results_df.sort_values(by='Similarity Score', ascending=False).reset_index(drop=True)
    
    # Format the score as a percentage for easier reading
    results_df['Similarity (%)'] = (results_df['Similarity Score'] * 100).round(2).astype(str) + '%'
    
    return results_df
