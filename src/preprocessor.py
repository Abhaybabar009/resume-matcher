import re
import string

try:
    import nltk
    from nltk.corpus import stopwords
    # Download stopwords if not already present
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    STOPWORDS = set(stopwords.words('english'))
except Exception as e:
    # Fallback basic stopwords if nltk fails to load/download
    print(f"Warning: NLTK stopwords could not be loaded ({e}). Using basic fallback.")
    STOPWORDS = {"i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once"}


def clean_text(text):
    """
    Cleans the input text by:
    1. Converting to lowercase
    2. Removing punctuation and special characters
    3. Removing stopwords
    4. Tokenizing and re-joining
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation and numbers
    # Replace anything that is not a letter or space with a space
    text = re.sub(f'[{re.escape(string.punctuation)}0-9]', ' ', text)

    # 3 & 4. Tokenize (split by space) and remove stopwords
    tokens = text.split()
    cleaned_tokens = [word for word in tokens if word not in STOPWORDS and len(word) > 1]

    # Re-join into a single string for models to consume
    return " ".join(cleaned_tokens)

if __name__ == "__main__":
    # Test the preprocessor
    sample = "Hello! I am a Software Engineer with 5+ years of experience in Python, Django, and NLP."
    print("Original:", sample)
    print("Cleaned:", clean_text(sample))
