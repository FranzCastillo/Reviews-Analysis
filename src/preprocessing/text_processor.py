"""
Text Processing Module

This module provides advanced text processing functionality
for preparing review text data for machine learning models.
"""

import pandas as pd
import numpy as np
import re
import nltk
import logging
from typing import List, Dict, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import spacy

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass


class TextProcessor:
    """
    A class for advanced text processing and feature extraction.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the text processor with configuration.
        
        Args:
            config: Dictionary containing text processing configuration
        """
        self.config = config
        self.setup_logging()
        self.load_nlp_models()
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def load_nlp_models(self):
        """Load NLP models and tools."""
        try:
            # Try to load spaCy model
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            self.logger.warning("spaCy model 'en_core_web_sm' not found. Some features may be limited.")
            self.nlp = None
            
        # Initialize stopwords
        try:
            from nltk.corpus import stopwords
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
            
        # Initialize stemmer and lemmatizer
        try:
            from nltk.stem import PorterStemmer
            from nltk.stem import WordNetLemmatizer
            self.stemmer = PorterStemmer()
            self.lemmatizer = WordNetLemmatizer()
        except:
            self.stemmer = None
            self.lemmatizer = None
            
    def tokenize_text(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        try:
            if self.nlp:
                doc = self.nlp(text)
                return [token.text.lower() for token in doc if not token.is_space]
            else:
                # Fallback to simple tokenization
                tokens = re.findall(r'\b\w+\b', text.lower())
                return tokens
        except:
            return text.lower().split()
            
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of tokens without stopwords
        """
        return [token for token in tokens if token not in self.stop_words]
        
    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """
        Apply stemming to tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of stemmed tokens
        """
        if self.stemmer:
            return [self.stemmer.stem(token) for token in tokens]
        return tokens
        
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Apply lemmatization to tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of lemmatized tokens
        """
        if self.lemmatizer:
            return [self.lemmatizer.lemmatize(token) for token in tokens]
        return tokens
        
    def extract_named_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of entity types and their values
        """
        entities = {'PERSON': [], 'ORG': [], 'GPE': [], 'PRODUCT': []}
        
        if self.nlp:
            try:
                doc = self.nlp(text)
                for ent in doc.ents:
                    if ent.label_ in entities:
                        entities[ent.label_].append(ent.text)
            except:
                pass
                
        return entities
        
    def extract_pos_tags(self, text: str) -> Dict[str, int]:
        """
        Extract part-of-speech tag counts.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of POS tags and their counts
        """
        pos_counts = {'NOUN': 0, 'VERB': 0, 'ADJ': 0, 'ADV': 0}
        
        if self.nlp:
            try:
                doc = self.nlp(text)
                for token in doc:
                    if token.pos_ in pos_counts:
                        pos_counts[token.pos_] += 1
            except:
                pass
                
        return pos_counts
        
    def preprocess_text(self, text: str, 
                       remove_stopwords: bool = True,
                       apply_stemming: bool = False,
                       apply_lemmatization: bool = True) -> str:
        """
        Preprocess text with various options.
        
        Args:
            text: Input text
            remove_stopwords: Whether to remove stopwords
            apply_stemming: Whether to apply stemming
            apply_lemmatization: Whether to apply lemmatization
            
        Returns:
            Preprocessed text
        """
        # Tokenize
        tokens = self.tokenize_text(text)
        
        # Remove stopwords
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)
            
        # Apply stemming or lemmatization
        if apply_stemming:
            tokens = self.stem_tokens(tokens)
        elif apply_lemmatization:
            tokens = self.lemmatize_tokens(tokens)
            
        # Remove short tokens
        tokens = [token for token in tokens if len(token) > 2]
        
        return ' '.join(tokens)
        
    def create_tfidf_features(self, texts: List[str], 
                             max_features: int = 1000,
                             ngram_range: Tuple[int, int] = (1, 2)) -> Tuple[np.ndarray, TfidfVectorizer]:
        """
        Create TF-IDF features from texts.
        
        Args:
            texts: List of texts
            max_features: Maximum number of features
            ngram_range: N-gram range for feature extraction
            
        Returns:
            Tuple of (feature matrix, fitted vectorizer)
        """
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english'
        )
        
        features = vectorizer.fit_transform(texts)
        
        self.logger.info(f"Created TF-IDF features: {features.shape}")
        return features.toarray(), vectorizer
        
    def create_bow_features(self, texts: List[str],
                           max_features: int = 1000) -> Tuple[np.ndarray, CountVectorizer]:
        """
        Create Bag of Words features from texts.
        
        Args:
            texts: List of texts
            max_features: Maximum number of features
            
        Returns:
            Tuple of (feature matrix, fitted vectorizer)
        """
        vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words='english'
        )
        
        features = vectorizer.fit_transform(texts)
        
        self.logger.info(f"Created BoW features: {features.shape}")
        return features.toarray(), vectorizer
        
    def extract_topics(self, texts: List[str], 
                      n_topics: int = 5,
                      max_features: int = 1000) -> Tuple[np.ndarray, LatentDirichletAllocation, List[str]]:
        """
        Extract topics using Latent Dirichlet Allocation.
        
        Args:
            texts: List of texts
            n_topics: Number of topics to extract
            max_features: Maximum number of features for LDA
            
        Returns:
            Tuple of (topic probabilities, fitted LDA model, topic descriptions)
        """
        # Create features for LDA
        vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words='english'
        )
        features = vectorizer.fit_transform(texts)
        
        # Fit LDA model
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42
        )
        topic_probs = lda.fit_transform(features)
        
        # Get topic descriptions
        feature_names = vectorizer.get_feature_names_out()
        topic_descriptions = []
        
        for topic_idx, topic in enumerate(lda.components_):
            top_words = [feature_names[i] for i in topic.argsort()[-10:][::-1]]
            topic_descriptions.append(f"Topic {topic_idx}: {', '.join(top_words)}")
            
        self.logger.info(f"Extracted {n_topics} topics")
        return topic_probs, lda, topic_descriptions
        
    def add_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add advanced text features to the DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with advanced text features
        """
        self.logger.info("Adding advanced text features...")
        
        # Preprocess text
        df['text_preprocessed'] = df['review_text_cleaned'].apply(
            lambda x: self.preprocess_text(x)
        )
        
        # Extract named entities
        self.logger.info("Extracting named entities...")
        entity_data = df['review_text_cleaned'].apply(self.extract_named_entities)
        
        # Convert entity data to features
        df['person_count'] = entity_data.apply(lambda x: len(x['PERSON']))
        df['org_count'] = entity_data.apply(lambda x: len(x['ORG']))
        df['location_count'] = entity_data.apply(lambda x: len(x['GPE']))
        df['product_count'] = entity_data.apply(lambda x: len(x['PRODUCT']))
        
        # Extract POS tag features
        self.logger.info("Extracting POS tag features...")
        pos_data = df['review_text_cleaned'].apply(self.extract_pos_tags)
        
        df['noun_count'] = pos_data.apply(lambda x: x['NOUN'])
        df['verb_count'] = pos_data.apply(lambda x: x['VERB'])
        df['adj_count'] = pos_data.apply(lambda x: x['ADJ'])
        df['adv_count'] = pos_data.apply(lambda x: x['ADV'])
        
        # Create TF-IDF features for top terms
        texts = df['text_preprocessed'].tolist()
        tfidf_features, tfidf_vectorizer = self.create_tfidf_features(
            texts, max_features=100
        )
        
        # Add top TF-IDF features as columns
        feature_names = tfidf_vectorizer.get_feature_names_out()
        for i, feature_name in enumerate(feature_names[:20]):  # Top 20 features
            df[f'tfidf_{feature_name}'] = tfidf_features[:, i]
            
        # Extract topics
        topic_probs, lda_model, topic_descriptions = self.extract_topics(
            texts, n_topics=5
        )
        
        # Add topic probabilities as features
        for i in range(topic_probs.shape[1]):
            df[f'topic_{i}_prob'] = topic_probs[:, i]
            
        # Save topic descriptions for reference
        df.attrs['topic_descriptions'] = topic_descriptions
        
        self.logger.info("Advanced text features added successfully")
        return df
        
    def create_text_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Create text embeddings using spaCy word vectors.
        
        Args:
            texts: List of texts
            
        Returns:
            Array of text embeddings
        """
        if not self.nlp or not self.nlp.has_pipe('word_vectors'):
            self.logger.warning("spaCy word vectors not available")
            return np.zeros((len(texts), 300))  # Default embedding size
            
        embeddings = []
        
        for text in texts:
            try:
                doc = self.nlp(text)
                # Use document vector (average of word vectors)
                embeddings.append(doc.vector)
            except:
                # Fallback to zero vector
                embeddings.append(np.zeros(self.nlp.vector_size))
                
        return np.array(embeddings)