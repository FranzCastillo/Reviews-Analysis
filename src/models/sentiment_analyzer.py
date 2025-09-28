"""
Sentiment Analysis Model

This module provides sentiment analysis functionality using
both traditional machine learning and transformer models.
"""

import pandas as pd
import numpy as np
import pickle
import logging
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from torch.nn.functional import softmax
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class SentimentAnalyzer:
    """
    A class for sentiment analysis using various approaches.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the sentiment analyzer with configuration.
        
        Args:
            config: Dictionary containing model configuration
        """
        self.config = config
        self.model = None
        self.vectorizer = None
        self.tokenizer = None
        self.transformer_model = None
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for training.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            Tuple of (features, labels)
        """
        # Use preprocessed text if available, otherwise use cleaned text
        if 'text_preprocessed' in df.columns:
            texts = df['text_preprocessed'].values
        else:
            texts = df['review_text_cleaned'].values
            
        # Create labels from sentiment_label or rating
        if 'sentiment_label' in df.columns:
            labels = df['sentiment_label'].values
        else:
            # Create labels from ratings
            labels = df['rating'].apply(
                lambda x: 'positive' if x >= 4 else 'negative' if x <= 2 else 'neutral'
            ).values
            
        return texts, labels
        
    def train_traditional_model(self, texts: np.ndarray, labels: np.ndarray,
                               algorithm: str = 'random_forest') -> Dict:
        """
        Train a traditional machine learning model for sentiment analysis.
        
        Args:
            texts: Array of text data
            labels: Array of sentiment labels
            algorithm: Algorithm to use ('random_forest' or 'logistic_regression')
            
        Returns:
            Dictionary containing training results
        """
        self.logger.info(f"Training traditional model: {algorithm}")
        
        # Create TF-IDF features
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english'
        )
        X = self.vectorizer.fit_transform(texts)
        
        # Split data
        test_size = self.config.get('test_size', 0.2)
        random_state = self.config.get('random_state', 42)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        
        # Train model
        if algorithm == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=random_state
            )
        elif algorithm == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=random_state,
                max_iter=1000
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
            
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        results = {
            'algorithm': algorithm,
            'accuracy': accuracy,
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'feature_count': X.shape[1]
        }
        
        self.logger.info(f"Model trained successfully. Accuracy: {accuracy:.4f}")
        return results
        
    def load_transformer_model(self, model_name: str = None):
        """
        Load a pre-trained transformer model for sentiment analysis.
        
        Args:
            model_name: Name of the model to load
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library not available")
            
        if model_name is None:
            model_name = self.config.get('model_name', 
                                       'cardiffnlp/twitter-roberta-base-sentiment-latest')
            
        self.logger.info(f"Loading transformer model: {model_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.transformer_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.transformer_model.eval()
            
            self.logger.info("Transformer model loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Error loading transformer model: {str(e)}")
            raise
            
    def predict_sentiment_transformer(self, texts: List[str]) -> List[Dict]:
        """
        Predict sentiment using transformer model.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of dictionaries containing predictions
        """
        if self.transformer_model is None:
            raise ValueError("Transformer model not loaded")
            
        predictions = []
        
        for text in texts:
            try:
                # Tokenize and encode
                inputs = self.tokenizer(text, return_tensors="pt", 
                                      truncation=True, max_length=512)
                
                # Get predictions
                with torch.no_grad():
                    outputs = self.transformer_model(**inputs)
                    probabilities = softmax(outputs.logits, dim=-1)
                    
                # Get predicted class and confidence
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = torch.max(probabilities).item()
                
                # Map class to label (model-specific)
                class_labels = ['negative', 'neutral', 'positive']  # Common mapping
                predicted_label = class_labels[predicted_class]
                
                predictions.append({
                    'sentiment': predicted_label,
                    'confidence': confidence,
                    'probabilities': probabilities.squeeze().tolist()
                })
                
            except Exception as e:
                self.logger.warning(f"Error predicting sentiment for text: {str(e)}")
                predictions.append({
                    'sentiment': 'neutral',
                    'confidence': 0.33,
                    'probabilities': [0.33, 0.34, 0.33]
                })
                
        return predictions
        
    def predict_sentiment_traditional(self, texts: List[str]) -> List[Dict]:
        """
        Predict sentiment using traditional ML model.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of dictionaries containing predictions
        """
        if self.model is None or self.vectorizer is None:
            raise ValueError("Traditional model not trained")
            
        # Transform texts
        X = self.vectorizer.transform(texts)
        
        # Get predictions and probabilities
        predictions = self.model.predict(X)
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X)
        else:
            probabilities = None
            
        results = []
        for i, pred in enumerate(predictions):
            result = {'sentiment': pred}
            
            if probabilities is not None:
                result['confidence'] = np.max(probabilities[i])
                result['probabilities'] = probabilities[i].tolist()
            else:
                result['confidence'] = 1.0
                result['probabilities'] = [1.0]
                
            results.append(result)
            
        return results
        
    def predict_sentiment(self, texts: List[str], model_type: str = None) -> List[Dict]:
        """
        Predict sentiment using the specified model type.
        
        Args:
            texts: List of texts to analyze
            model_type: Type of model to use ('transformer' or 'traditional')
            
        Returns:
            List of dictionaries containing predictions
        """
        if model_type is None:
            model_type = self.config.get('type', 'traditional')
            
        if model_type == 'transformer':
            if self.transformer_model is None:
                self.load_transformer_model()
            return self.predict_sentiment_transformer(texts)
        else:
            return self.predict_sentiment_traditional(texts)
            
    def analyze_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze sentiment for all reviews in a DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with sentiment predictions added
        """
        self.logger.info(f"Analyzing sentiment for {len(df)} reviews")
        
        # Prepare texts
        if 'text_preprocessed' in df.columns:
            texts = df['text_preprocessed'].tolist()
        else:
            texts = df['review_text_cleaned'].tolist()
            
        # Get predictions
        predictions = self.predict_sentiment(texts)
        
        # Add predictions to DataFrame
        df['predicted_sentiment'] = [pred['sentiment'] for pred in predictions]
        df['sentiment_confidence'] = [pred['confidence'] for pred in predictions]
        
        # Add probability columns if available
        if predictions and 'probabilities' in predictions[0]:
            prob_array = np.array([pred['probabilities'] for pred in predictions])
            if prob_array.shape[1] == 3:  # negative, neutral, positive
                df['sentiment_prob_negative'] = prob_array[:, 0]
                df['sentiment_prob_neutral'] = prob_array[:, 1]
                df['sentiment_prob_positive'] = prob_array[:, 2]
                
        self.logger.info("Sentiment analysis completed")
        return df
        
    def train_model(self, df: pd.DataFrame) -> Dict:
        """
        Train the sentiment analysis model.
        
        Args:
            df: DataFrame containing training data
            
        Returns:
            Dictionary containing training results
        """
        texts, labels = self.prepare_data(df)
        
        model_type = self.config.get('type', 'traditional')
        
        if model_type == 'transformer':
            # For transformer models, we typically use pre-trained models
            self.load_transformer_model()
            return {'model_type': 'transformer', 'status': 'loaded_pretrained'}
        else:
            algorithm = self.config.get('algorithm', 'random_forest')
            return self.train_traditional_model(texts, labels, algorithm)
            
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None and self.transformer_model is None:
            raise ValueError("No trained model to save")
            
        model_data = {
            'config': self.config,
            'model': self.model,
            'vectorizer': self.vectorizer,
            'model_type': self.config.get('type', 'traditional')
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
            
        self.logger.info(f"Model saved to {filepath}")
        
    def load_model(self, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
            
        self.config = model_data['config']
        self.model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        
        # Load transformer model if needed
        if model_data['model_type'] == 'transformer':
            self.load_transformer_model()
            
        self.logger.info(f"Model loaded from {filepath}")