#!/usr/bin/env python3
"""
Example script for preprocessing review data.

This script demonstrates how to clean and preprocess
raw review data for machine learning.
"""

import os
import sys

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import DataCleaner, TextProcessor
from utils import ConfigLoader, setup_logger
import pandas as pd


def main():
    """Main function to demonstrate data preprocessing."""
    
    # Setup logging
    logger = setup_logger('preprocess_data', 'logs/preprocess_data.log')
    logger.info("Starting data preprocessing example")
    
    # Load configuration
    config_loader = ConfigLoader()
    preprocessing_config = config_loader.get_preprocessing_config()
    
    # Initialize data cleaner and text processor
    data_cleaner = DataCleaner(preprocessing_config)
    text_processor = TextProcessor(preprocessing_config)
    
    # Load raw data
    raw_data_file = "data/raw/scraped_reviews.csv"
    
    if not os.path.exists(raw_data_file):
        logger.error(f"Raw data file not found: {raw_data_file}")
        logger.info("Please run scrape_reviews.py first to generate raw data")
        return
    
    logger.info(f"Loading raw data from {raw_data_file}")
    df = data_cleaner.load_raw_data(raw_data_file)
    
    if df.empty:
        logger.error("No data loaded from raw data file")
        return
    
    logger.info(f"Loaded {len(df)} raw reviews")
    
    # Step 1: Basic data cleaning
    logger.info("Step 1: Basic data cleaning")
    df_cleaned = data_cleaner.process_data(df)
    
    if df_cleaned.empty:
        logger.error("All data was filtered out during cleaning")
        return
    
    logger.info(f"After cleaning: {len(df_cleaned)} reviews remain")
    
    # Step 2: Advanced text processing
    logger.info("Step 2: Advanced text processing")
    df_processed = text_processor.add_advanced_features(df_cleaned)
    
    # Step 3: Save processed data
    processed_data_file = "data/processed/processed_reviews.csv"
    data_cleaner.save_processed_data(df_processed, processed_data_file)
    
    # Also save as JSON
    json_output = "data/processed/processed_reviews.json"
    data_cleaner.save_processed_data(df_processed, json_output)
    
    # Step 4: Generate data summary
    logger.info("Generating data summary...")
    
    summary = {
        'total_reviews': len(df_processed),
        'avg_rating': df_processed['rating'].mean(),
        'rating_distribution': df_processed['rating'].value_counts().to_dict(),
        'sentiment_distribution': df_processed.get('sentiment_label', pd.Series()).value_counts().to_dict(),
        'avg_text_length': df_processed.get('text_length', pd.Series()).mean(),
        'languages_detected': df_processed.get('detected_language', pd.Series()).value_counts().to_dict()
    }
    
    # Print summary
    print("\n" + "="*50)
    print("DATA PREPROCESSING SUMMARY")
    print("="*50)
    print(f"Total reviews processed: {summary['total_reviews']}")
    print(f"Average rating: {summary['avg_rating']:.2f}")
    print(f"Average text length: {summary.get('avg_text_length', 0):.0f} characters")
    
    print("\nRating Distribution:")
    for rating, count in sorted(summary['rating_distribution'].items()):
        print(f"  {rating} stars: {count} reviews")
    
    if summary['sentiment_distribution']:
        print("\nSentiment Distribution:")
        for sentiment, count in summary['sentiment_distribution'].items():
            print(f"  {sentiment}: {count} reviews")
    
    if summary['languages_detected']:
        print("\nLanguages Detected:")
        for lang, count in summary['languages_detected'].items():
            print(f"  {lang}: {count} reviews")
    
    print("="*50)
    
    # Step 5: Save summary to file
    summary_file = "data/processed/data_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("DATA PREPROCESSING SUMMARY\n")
        f.write("="*50 + "\n")
        f.write(f"Total reviews processed: {summary['total_reviews']}\n")
        f.write(f"Average rating: {summary['avg_rating']:.2f}\n")
        f.write(f"Average text length: {summary.get('avg_text_length', 0):.0f} characters\n")
        
        f.write("\nRating Distribution:\n")
        for rating, count in sorted(summary['rating_distribution'].items()):
            f.write(f"  {rating} stars: {count} reviews\n")
        
        if summary['sentiment_distribution']:
            f.write("\nSentiment Distribution:\n")
            for sentiment, count in summary['sentiment_distribution'].items():
                f.write(f"  {sentiment}: {count} reviews\n")
        
        if summary['languages_detected']:
            f.write("\nLanguages Detected:\n")
            for lang, count in summary['languages_detected'].items():
                f.write(f"  {lang}: {count} reviews\n")
    
    logger.info(f"Data summary saved to {summary_file}")
    logger.info("Data preprocessing example completed")


if __name__ == "__main__":
    main()