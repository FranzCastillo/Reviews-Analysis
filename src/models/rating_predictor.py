"""
Rating Prediction Model

This module provides functionality to predict review ratings
based on review text and other features.
"""

import pandas as pd
import numpy as np
import pickle
import logging
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


class RatingPredictor:
    """
    A class for predicting review ratings from text and features.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the rating predictor with configuration.
        
        Args:
            config: Dictionary containing model configuration
        """
        self.config = config
        self.model = None
        self.vectorizer = None
        self.scaler = None
        self.feature_columns = None
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features for training.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            Tuple of (features, target ratings)
        """
        features_list = []
        
        # Text features using TF-IDF
        if 'text_preprocessed' in df.columns:
            texts = df['text_preprocessed'].values
        else:
            texts = df['review_text_cleaned'].values
            
        if self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                ngram_range=(1, 2),
                stop_words='english'
            )
            text_features = self.vectorizer.fit_transform(texts).toarray()
        else:
            text_features = self.vectorizer.transform(texts).toarray()
            
        features_list.append(text_features)
        
        # Numerical features
        numerical_features = []
        potential_features = [
            'text_length', 'word_count', 'exclamation_count', 'question_count',
            'capital_ratio', 'sentiment_polarity', 'sentiment_subjectivity',
            'person_count', 'org_count', 'location_count', 'product_count',
            'noun_count', 'verb_count', 'adj_count', 'adv_count'
        ]
        
        # Add available numerical features
        for feature in potential_features:
            if feature in df.columns:
                numerical_features.append(feature)
                
        if numerical_features:
            if self.feature_columns is None:
                self.feature_columns = numerical_features
                
            num_features = df[self.feature_columns].fillna(0).values
            
            # Scale numerical features
            if self.scaler is None:
                self.scaler = StandardScaler()
                num_features = self.scaler.fit_transform(num_features)
            else:
                num_features = self.scaler.transform(num_features)
                
            features_list.append(num_features)
            
        # TF-IDF features from advanced text processing
        tfidf_features = []
        for col in df.columns:
            if col.startswith('tfidf_'):
                tfidf_features.append(col)
                
        if tfidf_features:
            tfidf_data = df[tfidf_features].fillna(0).values
            features_list.append(tfidf_data)
            
        # Topic features
        topic_features = []
        for col in df.columns:
            if col.startswith('topic_') and col.endswith('_prob'):
                topic_features.append(col)
                
        if topic_features:
            topic_data = df[topic_features].fillna(0).values
            features_list.append(topic_data)
            
        # Combine all features
        X = np.hstack(features_list)
        
        # Target variable
        y = df['rating'].values
        
        self.logger.info(f"Prepared features: {X.shape}, Target: {y.shape}")
        return X, y
        
    def train_model(self, df: pd.DataFrame, algorithm: str = None) -> Dict:
        """
        Train the rating prediction model.
        
        Args:
            df: DataFrame containing training data
            algorithm: Algorithm to use for training
            
        Returns:
            Dictionary containing training results
        """
        if algorithm is None:
            algorithm = self.config.get('algorithm', 'random_forest')
            
        self.logger.info(f"Training rating prediction model: {algorithm}")
        
        # Prepare features
        X, y = self.prepare_features(df)
        
        # Split data
        test_size = self.config.get('test_size', 0.2)
        random_state = self.config.get('random_state', 42)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train model
        if algorithm == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                random_state=random_state
            )
        elif algorithm == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                random_state=random_state
            )
        elif algorithm == 'linear_regression':
            self.model = LinearRegression()
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
            
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        
        # Clip predictions to valid rating range
        y_pred = np.clip(y_pred, 1, 5)
        
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results = {
            'algorithm': algorithm,
            'mse': mse,
            'rmse': np.sqrt(mse),
            'mae': mae,
            'r2_score': r2,
            'feature_count': X.shape[1]
        }
        
        self.logger.info(f"Model trained successfully. RMSE: {np.sqrt(mse):.4f}, R²: {r2:.4f}")
        return results
        
    def predict_ratings(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict ratings for reviews in a DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            Array of predicted ratings
        """
        if self.model is None:
            raise ValueError("Model not trained")
            
        X, _ = self.prepare_features(df)
        predictions = self.model.predict(X)
        
        # Clip predictions to valid rating range
        predictions = np.clip(predictions, 1, 5)
        
        return predictions
        
    def analyze_feature_importance(self) -> Dict:
        """
        Analyze feature importance for tree-based models.
        
        Returns:
            Dictionary containing feature importance information
        """
        if self.model is None:
            raise ValueError("Model not trained")
            
        if not hasattr(self.model, 'feature_importances_'):
            return {'message': 'Feature importance not available for this model type'}
            
        # Get feature names
        feature_names = []
        
        # TF-IDF features
        if self.vectorizer:
            tfidf_features = [f"tfidf_{name}" for name in self.vectorizer.get_feature_names_out()]
            feature_names.extend(tfidf_features)
            
        # Numerical features
        if self.feature_columns:
            feature_names.extend(self.feature_columns)
            
        # Additional features (simplified for now)
        remaining_features = len(self.model.feature_importances_) - len(feature_names)
        for i in range(remaining_features):
            feature_names.append(f"feature_{i}")
            
        # Create importance dictionary
        importances = self.model.feature_importances_
        feature_importance = dict(zip(feature_names, importances))
        
        # Sort by importance
        sorted_importance = sorted(
            feature_importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return {
            'feature_importance': dict(sorted_importance[:20]),  # Top 20
            'total_features': len(feature_names)
        }
        
    def predict_rating_with_confidence(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict ratings with confidence intervals (for ensemble models).
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            Tuple of (predictions, confidence_intervals)
        """
        if self.model is None:
            raise ValueError("Model not trained")
            
        X, _ = self.prepare_features(df)
        
        if hasattr(self.model, 'estimators_'):
            # For ensemble models, calculate prediction variance
            predictions = []
            for estimator in self.model.estimators_:
                pred = estimator.predict(X)
                predictions.append(np.clip(pred, 1, 5))
                
            predictions = np.array(predictions)
            mean_pred = np.mean(predictions, axis=0)
            std_pred = np.std(predictions, axis=0)
            
            # 95% confidence interval
            confidence_intervals = 1.96 * std_pred
            
            return mean_pred, confidence_intervals
        else:
            # For non-ensemble models, return simple predictions
            predictions = self.model.predict(X)
            predictions = np.clip(predictions, 1, 5)
            
            # Estimate confidence based on training error
            confidence_intervals = np.full(len(predictions), 0.5)  # Default confidence
            
            return predictions, confidence_intervals
            
    def analyze_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rating predictions and analysis to DataFrame.
        
        Args:
            df: DataFrame containing review data
            
        Returns:
            DataFrame with predictions added
        """
        self.logger.info(f"Predicting ratings for {len(df)} reviews")
        
        # Get predictions with confidence
        predictions, confidence = self.predict_rating_with_confidence(df)
        
        # Add to DataFrame
        df['predicted_rating'] = predictions
        df['rating_confidence'] = confidence
        
        # Calculate prediction error if actual ratings are available
        if 'rating' in df.columns:
            df['rating_error'] = abs(df['rating'] - df['predicted_rating'])
            df['rating_error_squared'] = (df['rating'] - df['predicted_rating']) ** 2
            
        # Add rating categories
        df['predicted_rating_category'] = pd.cut(
            df['predicted_rating'],
            bins=[0, 2, 3, 4, 5],
            labels=['Poor', 'Fair', 'Good', 'Excellent']
        )
        
        self.logger.info("Rating prediction completed")
        return df
        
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
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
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
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        
        self.logger.info(f"Model loaded from {filepath}")
        
    def cross_validate_model(self, df: pd.DataFrame, cv_folds: int = 5) -> Dict:
        """
        Perform cross-validation on the model.
        
        Args:
            df: DataFrame containing training data
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary containing cross-validation results
        """
        from sklearn.model_selection import cross_val_score
        
        X, y = self.prepare_features(df)
        
        if self.model is None:
            algorithm = self.config.get('algorithm', 'random_forest')
            if algorithm == 'random_forest':
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif algorithm == 'gradient_boosting':
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            else:
                model = LinearRegression()
        else:
            model = self.model
            
        # Perform cross-validation
        cv_scores = cross_val_score(
            model, X, y, 
            cv=cv_folds, 
            scoring='neg_mean_squared_error'
        )
        
        rmse_scores = np.sqrt(-cv_scores)
        
        results = {
            'cv_rmse_mean': rmse_scores.mean(),
            'cv_rmse_std': rmse_scores.std(),
            'cv_scores': rmse_scores.tolist(),
            'cv_folds': cv_folds
        }
        
        self.logger.info(f"Cross-validation completed. Mean RMSE: {rmse_scores.mean():.4f} ± {rmse_scores.std():.4f}")
        return results