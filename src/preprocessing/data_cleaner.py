"""
Data Cleaning Module

This module provides functionality to clean and preprocess raw review data.
"""

import pandas as pd
import numpy as np
import re
import logging
from typing import List, Dict, Optional
from textblob import TextBlob


class DataCleaner:
    """
    A class for cleaning and preprocessing review data.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the data cleaner with configuration.
        
        Args:
            config: Dictionary containing preprocessing configuration
        """
        self.config = config
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def load_raw_data(self, filepath: str) -> pd.DataFrame:
        """
        Load raw review data from file.
        
        Args:
            filepath: Path to the raw data file
            
        Returns:
            DataFrame containing raw review data
        """
        try:
            if filepath.endswith('.csv'):
                df = pd.read_csv(filepath)
            elif filepath.endswith('.json'):
                df = pd.read_json(filepath)
            else:
                raise ValueError("Unsupported file format. Use CSV or JSON.")
                
            self.logger.info(f"Loaded {len(df)} reviews from {filepath}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading data from {filepath}: {str(e)}")
            return pd.DataFrame()
            
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate reviews based on review text and reviewer name.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with duplicates removed
        """
        initial_count = len(df)
        
        # Remove duplicates based on review text and reviewer name
        df_cleaned = df.drop_duplicates(
            subset=['review_text', 'reviewer_name'], 
            keep='first'
        )
        
        removed_count = initial_count - len(df_cleaned)
        self.logger.info(f"Removed {removed_count} duplicate reviews")
        
        return df_cleaned
        
    def filter_by_length(self, df: pd.DataFrame, min_length: int = None) -> pd.DataFrame:
        """
        Filter reviews by minimum text length.
        
        Args:
            df: DataFrame containing review data
            min_length: Minimum review text length
            
        Returns:
            DataFrame with short reviews removed
        """
        if min_length is None:
            min_length = self.config.get('min_review_length', 10)
            
        initial_count = len(df)
        
        # Filter by review text length
        df_filtered = df[df['review_text'].str.len() >= min_length].copy()
        
        removed_count = initial_count - len(df_filtered)
        self.logger.info(f"Removed {removed_count} reviews shorter than {min_length} characters")
        
        return df_filtered
        
    def detect_language(self, text: str) -> str:
        """
        Detect the language of a text using TextBlob.
        
        Args:
            text: Text to analyze
            
        Returns:
            ISO language code
        """
        try:
            blob = TextBlob(text)
            return blob.detect_language()
        except:
            return 'unknown'
            
    def filter_by_language(self, df: pd.DataFrame, languages: List[str] = None) -> pd.DataFrame:
        """
        Filter reviews by language.
        
        Args:
            df: DataFrame containing review data
            languages: List of ISO language codes to keep
            
        Returns:
            DataFrame with reviews in specified languages only
        """
        if languages is None:
            languages = self.config.get('languages_to_keep', ['en'])
            
        initial_count = len(df)
        
        # Detect language for each review
        self.logger.info("Detecting languages...")
        df['detected_language'] = df['review_text'].apply(self.detect_language)
        
        # Filter by specified languages
        df_filtered = df[df['detected_language'].isin(languages)].copy()
        
        removed_count = initial_count - len(df_filtered)
        self.logger.info(f"Removed {removed_count} reviews not in languages: {languages}")
        
        return df_filtered
        
    def clean_text(self, text: str) -> str:
        """
        Clean review text by removing unwanted characters and formatting.
        
        Args:
            text: Raw review text
            
        Returns:
            Cleaned review text
        """
        if pd.isna(text):
            return ""
            
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
        
    def add_sentiment_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add sentiment analysis scores to the DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with sentiment scores added
        """
        if not self.config.get('sentiment_analysis', True):
            return df
            
        self.logger.info("Adding sentiment analysis scores...")
        
        def get_sentiment(text):
            """Get sentiment polarity and subjectivity."""
            try:
                blob = TextBlob(text)
                return pd.Series({
                    'sentiment_polarity': blob.sentiment.polarity,
                    'sentiment_subjectivity': blob.sentiment.subjectivity
                })
            except:
                return pd.Series({
                    'sentiment_polarity': 0.0,
                    'sentiment_subjectivity': 0.0
                })
        
        # Apply sentiment analysis
        sentiment_scores = df['review_text'].apply(get_sentiment)
        df = pd.concat([df, sentiment_scores], axis=1)
        
        # Add sentiment labels
        df['sentiment_label'] = df['sentiment_polarity'].apply(
            lambda x: 'positive' if x > 0.1 else 'negative' if x < -0.1 else 'neutral'
        )
        
        self.logger.info("Sentiment analysis completed")
        return df
        
    def normalize_ratings(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize rating values and handle missing ratings.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with normalized ratings
        """
        # Fill missing ratings with median
        median_rating = df['rating'].median()
        df['rating'] = df['rating'].fillna(median_rating)
        
        # Ensure ratings are within 1-5 range
        df['rating'] = df['rating'].clip(1, 5)
        
        # Add normalized rating (0-1 scale)
        df['rating_normalized'] = (df['rating'] - 1) / 4
        
        return df
        
    def add_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add text-based features to the DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with text features added
        """
        self.logger.info("Adding text features...")
        
        # Text length features
        df['text_length'] = df['review_text'].str.len()
        df['word_count'] = df['review_text'].str.split().str.len()
        
        # Exclamation and question marks
        df['exclamation_count'] = df['review_text'].str.count('!')
        df['question_count'] = df['review_text'].str.count('?')
        
        # Capital letters ratio
        df['capital_ratio'] = df['review_text'].apply(
            lambda x: sum(1 for c in x if c.isupper()) / len(x) if len(x) > 0 else 0
        )
        
        self.logger.info("Text features added")
        return df
        
    def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main method to process raw review data.
        
        Args:
            df: DataFrame containing raw review data
            
        Returns:
            DataFrame with cleaned and processed data
        """
        self.logger.info(f"Starting data processing with {len(df)} reviews")
        
        # Remove duplicates if configured
        if self.config.get('remove_duplicates', True):
            df = self.remove_duplicates(df)
            
        # Filter by minimum length
        df = self.filter_by_length(df)
        
        # Filter by language
        df = self.filter_by_language(df)
        
        # Clean text
        self.logger.info("Cleaning review text...")
        df['review_text_cleaned'] = df['review_text'].apply(self.clean_text)
        
        # Normalize ratings
        df = self.normalize_ratings(df)
        
        # Add sentiment scores
        df = self.add_sentiment_scores(df)
        
        # Add text features
        df = self.add_text_features(df)
        
        # Remove rows with empty cleaned text
        df = df[df['review_text_cleaned'].str.len() > 0].copy()
        
        self.logger.info(f"Data processing completed. Final dataset: {len(df)} reviews")
        return df
        
    def save_processed_data(self, df: pd.DataFrame, filepath: str):
        """
        Save processed data to file.
        
        Args:
            df: DataFrame containing processed data
            filepath: Output file path
        """
        try:
            if filepath.endswith('.csv'):
                df.to_csv(filepath, index=False)
            elif filepath.endswith('.json'):
                df.to_json(filepath, orient='records', indent=2)
            else:
                raise ValueError("Unsupported file format. Use CSV or JSON.")
                
            self.logger.info(f"Saved processed data to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving processed data to {filepath}: {str(e)}")