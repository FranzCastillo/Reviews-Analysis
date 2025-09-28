"""
Google Maps Reviews Scraper

This module scrapes reviews from Google Maps for a given location
and saves them as raw data.
"""

import time
import csv
import json
import logging
from datetime import datetime
from typing import List, Dict, Optional
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import pandas as pd


class GoogleMapsReviewsScraper:
    """
    A scraper for extracting reviews from Google Maps locations.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the scraper with configuration.
        
        Args:
            config: Dictionary containing scraper configuration
        """
        self.config = config
        self.driver = None
        self.reviews = []
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/scraper.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def setup_driver(self):
        """Setup Chrome WebDriver with options."""
        chrome_options = Options()
        for option in self.config.get('chrome_options', []):
            chrome_options.add_argument(option)
            
        self.driver = webdriver.Chrome(options=chrome_options)
        self.driver.implicitly_wait(10)
        
    def search_location(self, location_name: str) -> bool:
        """
        Search for a location on Google Maps.
        
        Args:
            location_name: Name of the location to search
            
        Returns:
            bool: True if location found, False otherwise
        """
        try:
            # Navigate to Google Maps
            self.driver.get("https://www.google.com/maps")
            
            # Find and click the search box
            search_box = WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.ID, "searchboxinput"))
            )
            search_box.clear()
            search_box.send_keys(location_name)
            
            # Click search button
            search_button = self.driver.find_element(By.ID, "searchbox-searchbutton")
            search_button.click()
            
            # Wait for results to load
            time.sleep(self.config.get('default_wait_time', 3))
            
            self.logger.info(f"Successfully searched for location: {location_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error searching for location {location_name}: {str(e)}")
            return False
            
    def scroll_to_load_reviews(self, max_reviews: int = 100):
        """
        Scroll to load more reviews.
        
        Args:
            max_reviews: Maximum number of reviews to load
        """
        try:
            # Find the reviews panel
            reviews_panel = self.driver.find_element(
                By.CSS_SELECTOR, 
                "div[data-value='Reviews']"
            )
            reviews_panel.click()
            
            time.sleep(2)
            
            # Scroll to load reviews
            scrollable_div = self.driver.find_element(
                By.CSS_SELECTOR,
                "div[role='main']"
            )
            
            last_height = self.driver.execute_script(
                "return arguments[0].scrollHeight", scrollable_div
            )
            
            while len(self.reviews) < max_reviews:
                # Scroll down
                self.driver.execute_script(
                    "arguments[0].scrollTop = arguments[0].scrollHeight", 
                    scrollable_div
                )
                
                # Wait for new content to load
                time.sleep(2)
                
                # Check if we've reached the bottom
                new_height = self.driver.execute_script(
                    "return arguments[0].scrollHeight", scrollable_div
                )
                
                if new_height == last_height:
                    break
                    
                last_height = new_height
                
        except Exception as e:
            self.logger.error(f"Error scrolling to load reviews: {str(e)}")
            
    def extract_reviews(self) -> List[Dict]:
        """
        Extract review data from the current page.
        
        Returns:
            List of dictionaries containing review data
        """
        reviews = []
        
        try:
            # Find all review elements
            review_elements = self.driver.find_elements(
                By.CSS_SELECTOR,
                "div[data-review-id]"
            )
            
            for element in review_elements:
                try:
                    review_data = self._extract_single_review(element)
                    if review_data:
                        reviews.append(review_data)
                        
                except Exception as e:
                    self.logger.warning(f"Error extracting single review: {str(e)}")
                    continue
                    
            self.logger.info(f"Extracted {len(reviews)} reviews")
            return reviews
            
        except Exception as e:
            self.logger.error(f"Error extracting reviews: {str(e)}")
            return []
            
    def _extract_single_review(self, element) -> Optional[Dict]:
        """
        Extract data from a single review element.
        
        Args:
            element: Selenium WebElement for the review
            
        Returns:
            Dictionary containing review data or None
        """
        try:
            review_data = {
                'review_id': element.get_attribute('data-review-id'),
                'timestamp': datetime.now().isoformat(),
                'rating': None,
                'review_text': '',
                'reviewer_name': '',
                'review_date': '',
                'helpful_count': 0
            }
            
            # Extract rating
            try:
                rating_element = element.find_element(
                    By.CSS_SELECTOR, 
                    "span[class*='kvMYJc']"
                )
                rating_text = rating_element.get_attribute('aria-label')
                if rating_text:
                    # Extract number from "X stars" format
                    rating = int(rating_text.split()[0])
                    review_data['rating'] = rating
            except:
                pass
                
            # Extract review text
            try:
                text_element = element.find_element(
                    By.CSS_SELECTOR,
                    "span[class*='wiI7pd']"
                )
                review_data['review_text'] = text_element.text
            except:
                pass
                
            # Extract reviewer name
            try:
                name_element = element.find_element(
                    By.CSS_SELECTOR,
                    "div[class*='d4r55']"
                )
                review_data['reviewer_name'] = name_element.text
            except:
                pass
                
            # Extract review date
            try:
                date_element = element.find_element(
                    By.CSS_SELECTOR,
                    "span[class*='rsqaWe']"
                )
                review_data['review_date'] = date_element.text
            except:
                pass
                
            return review_data
            
        except Exception as e:
            self.logger.warning(f"Error extracting single review data: {str(e)}")
            return None
            
    def scrape_location_reviews(self, location_name: str, max_reviews: int = None) -> List[Dict]:
        """
        Main method to scrape reviews for a location.
        
        Args:
            location_name: Name of the location to scrape
            max_reviews: Maximum number of reviews to scrape
            
        Returns:
            List of review dictionaries
        """
        if max_reviews is None:
            max_reviews = self.config.get('max_reviews_per_location', 100)
            
        try:
            self.setup_driver()
            
            if not self.search_location(location_name):
                return []
                
            self.scroll_to_load_reviews(max_reviews)
            reviews = self.extract_reviews()
            
            self.logger.info(f"Successfully scraped {len(reviews)} reviews for {location_name}")
            return reviews
            
        except Exception as e:
            self.logger.error(f"Error scraping reviews for {location_name}: {str(e)}")
            return []
            
        finally:
            if self.driver:
                self.driver.quit()
                
    def save_reviews(self, reviews: List[Dict], filename: str, format: str = 'csv'):
        """
        Save reviews to file.
        
        Args:
            reviews: List of review dictionaries
            filename: Output filename
            format: Output format ('csv' or 'json')
        """
        try:
            if format.lower() == 'csv':
                df = pd.DataFrame(reviews)
                df.to_csv(filename, index=False)
            elif format.lower() == 'json':
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(reviews, f, indent=2, ensure_ascii=False)
                    
            self.logger.info(f"Saved {len(reviews)} reviews to {filename}")
            
        except Exception as e:
            self.logger.error(f"Error saving reviews to {filename}: {str(e)}")