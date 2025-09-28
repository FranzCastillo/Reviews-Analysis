#!/usr/bin/env python3
"""
Main entry point for the Reviews Analysis Pipeline.

This script provides a command-line interface to run different
components of the reviews analysis pipeline.
"""

import argparse
import sys
import os

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from utils import setup_logger


def main():
    """Main function with command-line interface."""
    
    parser = argparse.ArgumentParser(
        description="Reviews Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py scrape --location "Starbucks NYC"
  python main.py preprocess --input data/raw/reviews.csv
  python main.py train --data data/processed/reviews.csv
  python main.py pipeline --full
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Scraping command
    scrape_parser = subparsers.add_parser('scrape', help='Scrape reviews from Google Maps')
    scrape_parser.add_argument('--location', required=True, help='Location name to scrape')
    scrape_parser.add_argument('--max-reviews', type=int, default=100, help='Maximum reviews to scrape')
    scrape_parser.add_argument('--output', default='data/raw/scraped_reviews.csv', help='Output file path')
    
    # Preprocessing command
    preprocess_parser = subparsers.add_parser('preprocess', help='Preprocess raw review data')
    preprocess_parser.add_argument('--input', required=True, help='Input raw data file')
    preprocess_parser.add_argument('--output', default='data/processed/processed_reviews.csv', help='Output file path')
    
    # Training command
    train_parser = subparsers.add_parser('train', help='Train AI models')
    train_parser.add_argument('--data', required=True, help='Processed data file for training')
    train_parser.add_argument('--models', nargs='+', choices=['sentiment', 'rating', 'classification'], 
                             default=['sentiment', 'rating', 'classification'], help='Models to train')
    
    # Pipeline command
    pipeline_parser = subparsers.add_parser('pipeline', help='Run complete pipeline')
    pipeline_parser.add_argument('--full', action='store_true', help='Run full pipeline')
    
    # Analysis command
    analysis_parser = subparsers.add_parser('analyze', help='Analyze reviews with trained models')
    analysis_parser.add_argument('--data', required=True, help='Data file to analyze')
    analysis_parser.add_argument('--output', default='data/processed/analyzed_reviews.csv', help='Output file path')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Setup logging
    logger = setup_logger('main', f'logs/{args.command}.log')
    logger.info(f"Starting Reviews Analysis Pipeline - Command: {args.command}")
    
    try:
        if args.command == 'scrape':
            run_scraping(args, logger)
        elif args.command == 'preprocess':
            run_preprocessing(args, logger)
        elif args.command == 'train':
            run_training(args, logger)
        elif args.command == 'pipeline':
            run_pipeline(args, logger)
        elif args.command == 'analyze':
            run_analysis(args, logger)
        else:
            logger.error(f"Unknown command: {args.command}")
            
    except Exception as e:
        logger.error(f"Error executing command {args.command}: {str(e)}")
        sys.exit(1)


def run_scraping(args, logger):
    """Run the scraping process."""
    from scraper import GoogleMapsReviewsScraper
    from utils import ConfigLoader
    
    logger.info(f"Starting review scraping for location: {args.location}")
    
    config = ConfigLoader().get_scraper_config()
    scraper = GoogleMapsReviewsScraper(config)
    
    reviews = scraper.scrape_location_reviews(
        location_name=args.location,
        max_reviews=args.max_reviews
    )
    
    if reviews:
        scraper.save_reviews(reviews, args.output, format="csv")
        logger.info(f"Successfully scraped {len(reviews)} reviews to {args.output}")
    else:
        logger.warning("No reviews were scraped")


def run_preprocessing(args, logger):
    """Run the preprocessing process."""
    from preprocessing import DataCleaner, TextProcessor
    from utils import ConfigLoader
    import pandas as pd
    
    logger.info(f"Starting data preprocessing for file: {args.input}")
    
    config = ConfigLoader().get_preprocessing_config()
    cleaner = DataCleaner(config)
    text_processor = TextProcessor(config)
    
    # Load and process data
    df = cleaner.load_raw_data(args.input)
    df_cleaned = cleaner.process_data(df)
    df_processed = text_processor.add_advanced_features(df_cleaned)
    
    # Save processed data
    cleaner.save_processed_data(df_processed, args.output)
    logger.info(f"Successfully processed {len(df_processed)} reviews to {args.output}")


def run_training(args, logger):
    """Run the model training process."""
    from models import SentimentAnalyzer, RatingPredictor, ReviewClassifier
    from utils import ConfigLoader
    import pandas as pd
    import json
    
    logger.info(f"Starting model training for models: {args.models}")
    
    config = ConfigLoader().get_models_config()
    df = pd.read_csv(args.data)
    
    results = {}
    
    if 'sentiment' in args.models:
        logger.info("Training sentiment analysis model...")
        sentiment_analyzer = SentimentAnalyzer(config.get('sentiment_model', {}))
        sentiment_results = sentiment_analyzer.train_model(df)
        sentiment_analyzer.save_model("models/sentiment_model.pkl")
        results['sentiment'] = sentiment_results
    
    if 'rating' in args.models:
        logger.info("Training rating prediction model...")
        rating_predictor = RatingPredictor(config.get('rating_model', {}))
        rating_results = rating_predictor.train_model(df)
        rating_predictor.save_model("models/rating_model.pkl")
        results['rating'] = rating_results
    
    if 'classification' in args.models:
        logger.info("Training review classification model...")
        classifier = ReviewClassifier(config.get('classification_model', {}))
        classification_results = classifier.train_model(df)
        classifier.save_model("models/classification_model.pkl")
        results['classification'] = classification_results
    
    # Save results
    with open("models/training_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info("Model training completed successfully")


def run_pipeline(args, logger):
    """Run the complete pipeline."""
    import subprocess
    
    logger.info("Starting complete pipeline execution")
    
    if args.full:
        # Run the full pipeline script
        result = subprocess.run([sys.executable, "examples/full_pipeline.py"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("Full pipeline completed successfully")
            print(result.stdout)
        else:
            logger.error("Full pipeline failed")
            print(result.stderr)
            sys.exit(1)
    else:
        logger.info("Use --full flag to run the complete pipeline")


def run_analysis(args, logger):
    """Run analysis on data with trained models."""
    from models import SentimentAnalyzer, RatingPredictor, ReviewClassifier
    from utils import ConfigLoader
    import pandas as pd
    
    logger.info(f"Starting analysis for file: {args.data}")
    
    df = pd.read_csv(args.data)
    config = ConfigLoader().get_models_config()
    
    # Load and apply models
    try:
        sentiment_analyzer = SentimentAnalyzer(config.get('sentiment_model', {}))
        sentiment_analyzer.load_model("models/sentiment_model.pkl")
        df = sentiment_analyzer.analyze_dataframe(df)
        logger.info("Applied sentiment analysis")
    except Exception as e:
        logger.warning(f"Could not apply sentiment analysis: {str(e)}")
    
    try:
        rating_predictor = RatingPredictor(config.get('rating_model', {}))
        rating_predictor.load_model("models/rating_model.pkl")
        df = rating_predictor.analyze_predictions(df)
        logger.info("Applied rating prediction")
    except Exception as e:
        logger.warning(f"Could not apply rating prediction: {str(e)}")
    
    try:
        classifier = ReviewClassifier(config.get('classification_model', {}))
        classifier.load_model("models/classification_model.pkl")
        df = classifier.analyze_dataframe(df)
        logger.info("Applied review classification")
    except Exception as e:
        logger.warning(f"Could not apply review classification: {str(e)}")
    
    # Save analyzed data
    df.to_csv(args.output, index=False)
    logger.info(f"Analysis completed. Results saved to {args.output}")


if __name__ == "__main__":
    main()