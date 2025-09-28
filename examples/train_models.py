#!/usr/bin/env python3
"""
Example script for training AI models on review data.

This script demonstrates how to train sentiment analysis,
rating prediction, and review classification models.
"""

import os
import sys
import json

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import SentimentAnalyzer, RatingPredictor, ReviewClassifier
from utils import ConfigLoader, setup_logger
import pandas as pd


def main():
    """Main function to demonstrate model training."""
    
    # Setup logging
    logger = setup_logger('train_models', 'logs/train_models.log')
    logger.info("Starting model training example")
    
    # Load configuration
    config_loader = ConfigLoader()
    models_config = config_loader.get_models_config()
    
    # Load processed data
    processed_data_file = "data/processed/processed_reviews.csv"
    
    if not os.path.exists(processed_data_file):
        logger.error(f"Processed data file not found: {processed_data_file}")
        logger.info("Please run preprocess_data.py first to generate processed data")
        return
    
    logger.info(f"Loading processed data from {processed_data_file}")
    df = pd.read_csv(processed_data_file)
    
    if df.empty:
        logger.error("No data loaded from processed data file")
        return
    
    logger.info(f"Loaded {len(df)} processed reviews")
    
    # Ensure we have required columns
    required_columns = ['review_text_cleaned', 'rating']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        return
    
    results = {}
    
    # Model 1: Sentiment Analysis
    logger.info("Training Sentiment Analysis Model...")
    try:
        sentiment_config = models_config.get('sentiment_model', {})
        sentiment_analyzer = SentimentAnalyzer(sentiment_config)
        
        sentiment_results = sentiment_analyzer.train_model(df)
        sentiment_analyzer.save_model("models/sentiment_model.pkl")
        
        # Analyze sentiment for all reviews
        df_with_sentiment = sentiment_analyzer.analyze_dataframe(df)
        results['sentiment_analysis'] = sentiment_results
        
        logger.info(f"Sentiment model trained successfully: {sentiment_results.get('accuracy', 'N/A')}")
        
    except Exception as e:
        logger.error(f"Error training sentiment model: {str(e)}")
        results['sentiment_analysis'] = {'error': str(e)}
    
    # Model 2: Rating Prediction
    logger.info("Training Rating Prediction Model...")
    try:
        rating_config = models_config.get('rating_model', {})
        if not rating_config:
            rating_config = {'algorithm': 'random_forest'}
            
        rating_predictor = RatingPredictor(rating_config)
        
        rating_results = rating_predictor.train_model(df)
        rating_predictor.save_model("models/rating_model.pkl")
        
        # Analyze ratings for all reviews
        df_with_ratings = rating_predictor.analyze_predictions(df)
        results['rating_prediction'] = rating_results
        
        # Get feature importance
        feature_importance = rating_predictor.analyze_feature_importance()
        results['rating_prediction']['feature_importance'] = feature_importance
        
        logger.info(f"Rating model trained successfully: RMSE = {rating_results.get('rmse', 'N/A'):.4f}")
        
    except Exception as e:
        logger.error(f"Error training rating model: {str(e)}")
        results['rating_prediction'] = {'error': str(e)}
    
    # Model 3: Review Classification
    logger.info("Training Review Classification Model...")
    try:
        classification_config = models_config.get('classification_model', {})
        if not classification_config:
            classification_config = {'algorithm': 'random_forest'}
            
        review_classifier = ReviewClassifier(classification_config)
        
        classification_results = review_classifier.train_model(df)
        review_classifier.save_model("models/classification_model.pkl")
        
        # Analyze categories for all reviews
        df_with_categories = review_classifier.analyze_dataframe(df)
        
        # Get category insights
        category_insights = review_classifier.get_category_insights(df_with_categories)
        
        results['review_classification'] = classification_results
        results['review_classification']['insights'] = category_insights
        
        logger.info(f"Classification model trained successfully: Accuracy = {classification_results.get('overall_accuracy', 'N/A'):.4f}")
        
    except Exception as e:
        logger.error(f"Error training classification model: {str(e)}")
        results['review_classification'] = {'error': str(e)}
    
    # Save final analyzed dataset
    final_df = df.copy()
    
    # Merge results from all models
    if 'sentiment_analysis' in results and 'error' not in results['sentiment_analysis']:
        try:
            final_df = sentiment_analyzer.analyze_dataframe(final_df)
        except:
            pass
    
    if 'rating_prediction' in results and 'error' not in results['rating_prediction']:
        try:
            final_df = rating_predictor.analyze_predictions(final_df)
        except:
            pass
    
    if 'review_classification' in results and 'error' not in results['review_classification']:
        try:
            final_df = review_classifier.analyze_dataframe(final_df)
        except:
            pass
    
    # Save final analyzed dataset
    final_output_file = "data/processed/analyzed_reviews.csv"
    final_df.to_csv(final_output_file, index=False)
    logger.info(f"Final analyzed dataset saved to {final_output_file}")
    
    # Save training results
    results_file = "models/training_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Print results summary
    print("\n" + "="*60)
    print("MODEL TRAINING RESULTS SUMMARY")
    print("="*60)
    
    if 'sentiment_analysis' in results:
        if 'error' in results['sentiment_analysis']:
            print(f"Sentiment Analysis: ERROR - {results['sentiment_analysis']['error']}")
        else:
            acc = results['sentiment_analysis'].get('accuracy', 'N/A')
            print(f"Sentiment Analysis: Accuracy = {acc}")
    
    if 'rating_prediction' in results:
        if 'error' in results['rating_prediction']:
            print(f"Rating Prediction: ERROR - {results['rating_prediction']['error']}")
        else:
            rmse = results['rating_prediction'].get('rmse', 'N/A')
            r2 = results['rating_prediction'].get('r2_score', 'N/A')
            print(f"Rating Prediction: RMSE = {rmse:.4f}, R² = {r2:.4f}")
    
    if 'review_classification' in results:
        if 'error' in results['review_classification']:
            print(f"Review Classification: ERROR - {results['review_classification']['error']}")
        else:
            acc = results['review_classification'].get('overall_accuracy', 'N/A')
            n_categories = results['review_classification'].get('n_categories', 'N/A')
            print(f"Review Classification: Accuracy = {acc:.4f}, Categories = {n_categories}")
    
    print("="*60)
    print(f"Training results saved to: {results_file}")
    print(f"Analyzed dataset saved to: {final_output_file}")
    print("="*60)
    
    logger.info("Model training example completed")


if __name__ == "__main__":
    main()