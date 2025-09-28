"""
Review Classification Model

This module provides functionality to classify reviews into
different categories (e.g., service, food, ambiance, etc.).
"""

import pandas as pd
import numpy as np
import pickle
import logging
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report, accuracy_score, multilabel_confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer


class ReviewClassifier:
    """
    A class for classifying reviews into different categories.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the review classifier with configuration.
        
        Args:
            config: Dictionary containing model configuration
        """
        self.config = config
        self.model = None
        self.vectorizer = None
        self.label_binarizer = None
        self.categories = None
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def define_categories(self) -> List[str]:
        """
        Define review categories based on common aspects.
        
        Returns:
            List of category names
        """
        default_categories = [
            'food_quality',
            'service',
            'ambiance',
            'price_value',
            'cleanliness',
            'location',
            'staff_behavior',
            'wait_time',
            'portion_size',
            'atmosphere'
        ]
        
        return self.config.get('categories', default_categories)
        
    def create_category_keywords(self) -> Dict[str, List[str]]:
        """
        Create keyword mappings for each category.
        
        Returns:
            Dictionary mapping categories to keywords
        """
        keyword_mapping = {
            'food_quality': [
                'delicious', 'tasty', 'flavor', 'fresh', 'quality', 'ingredients',
                'seasoning', 'cooked', 'preparation', 'dish', 'meal', 'cuisine',
                'recipe', 'spicy', 'sweet', 'salty', 'texture'
            ],
            'service': [
                'service', 'server', 'waiter', 'waitress', 'staff', 'attentive',
                'friendly', 'helpful', 'professional', 'courteous', 'rude',
                'slow', 'fast', 'efficient', 'knowledgeable'
            ],
            'ambiance': [
                'atmosphere', 'ambiance', 'environment', 'setting', 'mood',
                'lighting', 'music', 'noise', 'quiet', 'loud', 'comfortable',
                'cozy', 'romantic', 'casual', 'elegant', 'decor'
            ],
            'price_value': [
                'price', 'cost', 'expensive', 'cheap', 'affordable', 'value',
                'worth', 'money', 'budget', 'overpriced', 'reasonable',
                'deal', 'discount', 'promotion'
            ],
            'cleanliness': [
                'clean', 'dirty', 'hygiene', 'sanitary', 'tidy', 'messy',
                'spotless', 'filthy', 'bathroom', 'restroom', 'table',
                'floor', 'kitchen', 'organized'
            ],
            'location': [
                'location', 'parking', 'accessibility', 'convenient', 'close',
                'far', 'downtown', 'neighborhood', 'area', 'address',
                'directions', 'easy to find'
            ],
            'staff_behavior': [
                'staff', 'employee', 'manager', 'host', 'hostess', 'behavior',
                'attitude', 'welcoming', 'greeting', 'smile', 'polite',
                'impolite', 'respectful', 'disrespectful'
            ],
            'wait_time': [
                'wait', 'waiting', 'time', 'quick', 'slow', 'fast', 'delay',
                'prompt', 'immediate', 'long', 'short', 'patient', 'impatient',
                'reservation', 'seated'
            ],
            'portion_size': [
                'portion', 'size', 'amount', 'quantity', 'serving', 'big',
                'small', 'large', 'huge', 'tiny', 'generous', 'sufficient',
                'filling', 'satisfying'
            ],
            'atmosphere': [
                'vibe', 'feel', 'energy', 'busy', 'crowded', 'empty', 'lively',
                'calm', 'relaxed', 'upbeat', 'family-friendly', 'kid-friendly',
                'date night', 'business'
            ]
        }
        
        return keyword_mapping
        
    def extract_category_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract category labels based on keyword matching.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with category labels added
        """
        self.logger.info("Extracting category labels from review text...")
        
        categories = self.define_categories()
        keyword_mapping = self.create_category_keywords()
        
        # Initialize category columns
        for category in categories:
            df[f'category_{category}'] = 0
            
        # Extract labels based on keywords
        for idx, row in df.iterrows():
            text = str(row.get('review_text_cleaned', '')) + ' ' + str(row.get('text_preprocessed', ''))
            text = text.lower()
            
            for category, keywords in keyword_mapping.items():
                if f'category_{category}' in df.columns:
                    # Check if any keywords are present
                    keyword_found = any(keyword in text for keyword in keywords)
                    if keyword_found:
                        df.at[idx, f'category_{category}'] = 1
                        
        self.logger.info("Category label extraction completed")
        return df
        
    def prepare_multilabel_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for multi-label classification.
        
        Args:
            df: DataFrame containing review data with category labels
            
        Returns:
            Tuple of (features, multi-label targets)
        """
        # Text features
        if 'text_preprocessed' in df.columns:
            texts = df['text_preprocessed'].values
        else:
            texts = df['review_text_cleaned'].values
            
        if self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 2),
                stop_words='english'
            )
            X = self.vectorizer.fit_transform(texts).toarray()
        else:
            X = self.vectorizer.transform(texts).toarray()
            
        # Category labels
        categories = self.define_categories()
        category_columns = [f'category_{cat}' for cat in categories]
        
        # Filter existing columns
        existing_columns = [col for col in category_columns if col in df.columns]
        
        if not existing_columns:
            raise ValueError("No category columns found. Run extract_category_labels first.")
            
        y = df[existing_columns].values
        
        self.logger.info(f"Prepared features: {X.shape}, Labels: {y.shape}")
        return X, y
        
    def train_model(self, df: pd.DataFrame, algorithm: str = None) -> Dict:
        """
        Train the multi-label classification model.
        
        Args:
            df: DataFrame containing training data
            algorithm: Algorithm to use for training
            
        Returns:
            Dictionary containing training results
        """
        if algorithm is None:
            algorithm = self.config.get('algorithm', 'random_forest')
            
        self.logger.info(f"Training multi-label classification model: {algorithm}")
        
        # Extract category labels if not present
        categories = self.define_categories()
        category_columns = [f'category_{cat}' for cat in categories]
        existing_columns = [col for col in category_columns if col in df.columns]
        
        if not existing_columns:
            df = self.extract_category_labels(df)
            
        # Prepare features
        X, y = self.prepare_multilabel_data(df)
        
        # Split data
        test_size = self.config.get('test_size', 0.2)
        random_state = self.config.get('random_state', 42)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train model
        if algorithm == 'random_forest':
            base_model = RandomForestClassifier(
                n_estimators=100,
                random_state=random_state
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
            
        # Use OneVsRestClassifier for multi-label classification
        self.model = OneVsRestClassifier(base_model)
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Per-class metrics
        category_names = [f'category_{cat}' for cat in self.define_categories()]
        existing_category_names = [col for col in category_names if f'{col}' in df.columns]
        
        class_report = {}
        for i, category in enumerate(existing_category_names):
            if i < y_test.shape[1]:
                class_accuracy = accuracy_score(y_test[:, i], y_pred[:, i])
                class_report[category] = {
                    'accuracy': class_accuracy,
                    'support': int(np.sum(y_test[:, i]))
                }
        
        results = {
            'algorithm': algorithm,
            'overall_accuracy': accuracy,
            'class_report': class_report,
            'feature_count': X.shape[1],
            'n_categories': y.shape[1]
        }
        
        self.logger.info(f"Model trained successfully. Overall accuracy: {accuracy:.4f}")
        return results
        
    def predict_categories(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict categories for reviews in a DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            Array of predicted category labels
        """
        if self.model is None:
            raise ValueError("Model not trained")
            
        X, _ = self.prepare_multilabel_data(df)
        predictions = self.model.predict(X)
        
        return predictions
        
    def predict_categories_with_probability(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict categories with probability scores.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if self.model is None:
            raise ValueError("Model not trained")
            
        X, _ = self.prepare_multilabel_data(df)
        
        predictions = self.model.predict(X)
        
        if hasattr(self.model, 'predict_proba'):
            # For some models, predict_proba might not work with OneVsRestClassifier
            try:
                probabilities = self.model.predict_proba(X)
            except:
                probabilities = self.model.decision_function(X)
        else:
            probabilities = self.model.decision_function(X)
            
        return predictions, probabilities
        
    def analyze_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze categories for all reviews in a DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with category predictions added
        """
        self.logger.info(f"Analyzing categories for {len(df)} reviews")
        
        # Ensure we have required text columns
        if 'text_preprocessed' not in df.columns and 'review_text_cleaned' not in df.columns:
            raise ValueError("DataFrame must contain 'text_preprocessed' or 'review_text_cleaned' column")
            
        # Add category labels if not present (for feature extraction)
        categories = self.define_categories()
        category_columns = [f'category_{cat}' for cat in categories]
        existing_columns = [col for col in category_columns if col in df.columns]
        
        if not existing_columns:
            df_temp = self.extract_category_labels(df.copy())
        else:
            df_temp = df.copy()
            
        # Get predictions with probabilities
        predictions, probabilities = self.predict_categories_with_probability(df_temp)
        
        # Add predictions to DataFrame
        for i, category in enumerate(categories):
            col_name = f'category_{category}'
            if i < predictions.shape[1]:
                df[f'predicted_{col_name}'] = predictions[:, i]
                
                # Add probability scores if available
                if isinstance(probabilities, np.ndarray) and probabilities.ndim == 2:
                    if i < probabilities.shape[1]:
                        df[f'prob_{col_name}'] = probabilities[:, i]
                        
        # Add summary statistics
        df['total_predicted_categories'] = np.sum(predictions, axis=1)
        df['max_category_prob'] = np.max(probabilities, axis=1) if isinstance(probabilities, np.ndarray) else 0
        
        # Get dominant categories
        if predictions.shape[1] > 0:
            dominant_category_indices = np.argmax(probabilities, axis=1) if isinstance(probabilities, np.ndarray) else np.argmax(predictions, axis=1)
            df['dominant_category'] = [categories[i] if i < len(categories) else 'unknown' for i in dominant_category_indices]
        
        self.logger.info("Category analysis completed")
        return df
        
    def get_category_insights(self, df: pd.DataFrame) -> Dict:
        """
        Get insights about category distribution and patterns.
        
        Args:
            df: DataFrame with category predictions
            
        Returns:
            Dictionary containing category insights
        """
        insights = {}
        
        # Category frequency analysis
        categories = self.define_categories()
        category_freq = {}
        
        for category in categories:
            pred_col = f'predicted_category_{category}'
            if pred_col in df.columns:
                freq = df[pred_col].sum()
                category_freq[category] = int(freq)
                
        insights['category_frequency'] = category_freq
        
        # Most common category combinations
        if 'total_predicted_categories' in df.columns:
            insights['avg_categories_per_review'] = df['total_predicted_categories'].mean()
            insights['category_distribution'] = df['total_predicted_categories'].value_counts().to_dict()
            
        # Category correlation with ratings
        if 'rating' in df.columns:
            category_rating_corr = {}
            for category in categories:
                pred_col = f'predicted_category_{category}'
                if pred_col in df.columns:
                    corr = df[[pred_col, 'rating']].corr().iloc[0, 1]
                    if not np.isnan(corr):
                        category_rating_corr[category] = corr
                        
            insights['category_rating_correlation'] = category_rating_corr
            
        return insights
        
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No trained model to save")
            
        model_data = {
            'config': self.config,
            'model': self.model,
            'vectorizer': self.vectorizer,
            'categories': self.define_categories()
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
        self.categories = model_data['categories']
        
        self.logger.info(f"Model loaded from {filepath}")