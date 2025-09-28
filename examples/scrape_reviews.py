#!/usr/bin/env python3
"""
Example script for scraping Google Maps reviews.

This script demonstrates how to use the GoogleMapsReviewsScraper
to collect reviews from a specific location.
"""

import os
import sys

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from scraper import GoogleMapsReviewsScraper
from utils import ConfigLoader, setup_logger


def main():
    """Main function to demonstrate review scraping."""
    
    # Setup logging
    logger = setup_logger('scrape_reviews', 'logs/scrape_reviews.log')
    logger.info("Starting review scraping example")
    
    # Load configuration
    config_loader = ConfigLoader()
    scraper_config = config_loader.get_scraper_config()
    
    # Initialize scraper
    scraper = GoogleMapsReviewsScraper(scraper_config)
    
    # Example locations to scrape
    locations = [
        "Starbucks New York Times Square",
        "McDonald's Central Park NYC",
        "The Plaza Hotel New York"
    ]
    
    all_reviews = []
    
    for location in locations:
        logger.info(f"Scraping reviews for: {location}")
        
        try:
            # Scrape reviews for this location
            reviews = scraper.scrape_location_reviews(
                location_name=location,
                max_reviews=50  # Limit for demo purposes
            )
            
            if reviews:
                # Add location information to each review
                for review in reviews:
                    review['location_name'] = location
                    
                all_reviews.extend(reviews)
                logger.info(f"Successfully scraped {len(reviews)} reviews for {location}")
            else:
                logger.warning(f"No reviews found for {location}")
                
        except Exception as e:
            logger.error(f"Error scraping {location}: {str(e)}")
            continue
    
    if all_reviews:
        # Save all reviews to file
        output_file = "data/raw/scraped_reviews.csv"
        scraper.save_reviews(
            reviews=all_reviews,
            filename=output_file,
            format="csv"
        )
        
        logger.info(f"Saved {len(all_reviews)} total reviews to {output_file}")
        
        # Also save as JSON for backup
        json_output = "data/raw/scraped_reviews.json"
        scraper.save_reviews(
            reviews=all_reviews,
            filename=json_output,
            format="json"
        )
        
        logger.info(f"Backup saved to {json_output}")
        
    else:
        logger.warning("No reviews were successfully scraped")
    
    logger.info("Review scraping example completed")


if __name__ == "__main__":
    main()