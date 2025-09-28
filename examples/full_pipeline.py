#!/usr/bin/env python3
"""
Complete pipeline example.

This script demonstrates the full reviews analysis pipeline:
1. Scraping Google Maps reviews
2. Preprocessing the data
3. Training AI models
4. Generating insights and visualizations
"""

import os
import sys
import subprocess

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import setup_logger


def run_script(script_path, script_name):
    """
    Run a Python script and handle errors.
    
    Args:
        script_path: Path to the script
        script_name: Name of the script for logging
    
    Returns:
        bool: True if successful, False otherwise
    """
    logger = setup_logger('full_pipeline')
    
    try:
        logger.info(f"Running {script_name}...")
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=True, text=True, timeout=1800)  # 30 minute timeout
        
        if result.returncode == 0:
            logger.info(f"{script_name} completed successfully")
            if result.stdout:
                logger.info(f"{script_name} output:\n{result.stdout}")
            return True
        else:
            logger.error(f"{script_name} failed with return code {result.returncode}")
            if result.stderr:
                logger.error(f"{script_name} error:\n{result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error(f"{script_name} timed out after 30 minutes")
        return False
    except Exception as e:
        logger.error(f"Error running {script_name}: {str(e)}")
        return False


def main():
    """Main function to run the complete pipeline."""
    
    logger = setup_logger('full_pipeline', 'logs/full_pipeline.log')
    logger.info("Starting complete reviews analysis pipeline")
    
    # Get the examples directory
    examples_dir = os.path.dirname(__file__)
    
    # Pipeline steps
    pipeline_steps = [
        ("scrape_reviews.py", "Review Scraping"),
        ("preprocess_data.py", "Data Preprocessing"),
        ("train_models.py", "Model Training")
    ]
    
    successful_steps = 0
    total_steps = len(pipeline_steps)
    
    print("="*60)
    print("REVIEWS ANALYSIS PIPELINE")
    print("="*60)
    print(f"Running {total_steps} pipeline steps...\n")
    
    for i, (script_file, step_name) in enumerate(pipeline_steps, 1):
        script_path = os.path.join(examples_dir, script_file)
        
        print(f"Step {i}/{total_steps}: {step_name}")
        print("-" * 40)
        
        if not os.path.exists(script_path):
            logger.error(f"Script not found: {script_path}")
            print(f"❌ ERROR: Script not found: {script_file}")
            continue
        
        success = run_script(script_path, step_name)
        
        if success:
            successful_steps += 1
            print(f"✅ {step_name} completed successfully")
        else:
            print(f"❌ {step_name} failed")
            logger.warning(f"{step_name} failed, but continuing with pipeline...")
        
        print()  # Add blank line between steps
    
    # Pipeline summary
    print("="*60)
    print("PIPELINE SUMMARY")
    print("="*60)
    print(f"Completed steps: {successful_steps}/{total_steps}")
    
    if successful_steps == total_steps:
        print("🎉 All pipeline steps completed successfully!")
        logger.info("Complete pipeline executed successfully")
        
        # Generate final summary
        print("\nGenerated Files:")
        files_to_check = [
            ("data/raw/scraped_reviews.csv", "Raw scraped reviews"),
            ("data/processed/processed_reviews.csv", "Processed reviews"),
            ("data/processed/analyzed_reviews.csv", "AI-analyzed reviews"),
            ("models/sentiment_model.pkl", "Sentiment analysis model"),
            ("models/rating_model.pkl", "Rating prediction model"),
            ("models/classification_model.pkl", "Review classification model"),
            ("models/training_results.json", "Model training results")
        ]
        
        for file_path, description in files_to_check:
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                print(f"  ✅ {description}: {file_path} ({file_size:,} bytes)")
            else:
                print(f"  ❌ {description}: {file_path} (not found)")
        
    else:
        print(f"⚠️  Pipeline completed with {total_steps - successful_steps} failed steps")
        logger.warning(f"Pipeline completed with {total_steps - successful_steps} failed steps")
    
    print("="*60)
    
    # Usage instructions
    print("\nNext Steps:")
    print("1. Check the generated files in data/ and models/ directories")
    print("2. Review the logs in logs/ directory for detailed information")
    print("3. Use the trained models for analysis of new review data")
    print("4. Modify configuration in config/config.yaml for different settings")
    
    logger.info("Complete pipeline execution finished")


if __name__ == "__main__":
    main()