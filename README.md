# Reviews Analysis Pipeline

A comprehensive toolkit for scraping Google Maps reviews, preprocessing data, and building AI models for review analysis.

## 🚀 Features

- **Google Maps Reviews Scraping**: Automated collection of reviews from Google Maps locations
- **Data Preprocessing**: Clean and preprocess raw review data for machine learning
- **AI Models**: Multiple machine learning models for sentiment analysis, rating prediction, and review classification
- **Full Pipeline**: End-to-end automated pipeline from raw data to trained models
- **Configurable**: Flexible configuration system for easy customization

## 📋 Pipeline Overview

This project implements a complete reviews analysis pipeline with three main components:

1. **📊 Data Collection**: Scrape reviews from Google Maps to create raw datasets
2. **🧹 Data Preprocessing**: Clean and preprocess raw data to create analysis-ready datasets  
3. **🤖 AI Models**: Train machine learning models for sentiment analysis, rating prediction, and review classification

## 🏗️ Project Structure

```
Reviews-Analysis/
├── src/                          # Source code modules
│   ├── scraper/                  # Google Maps scraping functionality
│   │   ├── __init__.py
│   │   └── google_maps_scraper.py
│   ├── preprocessing/            # Data cleaning and preprocessing
│   │   ├── __init__.py
│   │   ├── data_cleaner.py
│   │   └── text_processor.py
│   ├── models/                   # AI models and training
│   │   ├── __init__.py
│   │   ├── sentiment_analyzer.py
│   │   ├── rating_predictor.py
│   │   └── review_classifier.py
│   └── __init__.py
├── config/                       # Configuration files
│   └── config.yaml
├── data/                         # Data storage
│   ├── raw/                      # Raw scraped data
│   └── processed/                # Cleaned and processed data
├── models/                       # Trained model storage
├── logs/                         # Application logs
├── examples/                     # Example scripts and usage
│   ├── scrape_reviews.py
│   ├── preprocess_data.py
│   ├── train_models.py
│   └── full_pipeline.py
├── utils/                        # Utility functions
│   ├── __init__.py
│   ├── config_loader.py
│   └── logger.py
├── tests/                        # Test files
├── docs/                         # Documentation
├── requirements.txt              # Python dependencies
└── README.md
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/FranzCastillo/Reviews-Analysis.git
   cd Reviews-Analysis
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Chrome WebDriver** (for scraping):
   - Download ChromeDriver from https://chromedriver.chromium.org/
   - Add it to your system PATH or place it in the project directory

5. **Download spaCy language model** (optional, for advanced text processing):
   ```bash
   python -m spacy download en_core_web_sm
   ```

## 🚦 Quick Start

### Option 1: Run the Complete Pipeline

Run the entire pipeline with one command:

```bash
python examples/full_pipeline.py
```

This will:
1. Scrape reviews from example locations
2. Clean and preprocess the data
3. Train all AI models
4. Generate analysis results

### Option 2: Run Individual Steps

#### Step 1: Scrape Reviews
```bash
python examples/scrape_reviews.py
```

#### Step 2: Preprocess Data
```bash
python examples/preprocess_data.py
```

#### Step 3: Train Models
```bash
python examples/train_models.py
```

## 📖 Usage Guide

### 1. Scraping Reviews

```python
from src.scraper import GoogleMapsReviewsScraper
from utils import ConfigLoader

# Load configuration
config = ConfigLoader().get_scraper_config()

# Initialize scraper
scraper = GoogleMapsReviewsScraper(config)

# Scrape reviews
reviews = scraper.scrape_location_reviews(
    location_name="Starbucks Times Square NYC",
    max_reviews=100
)

# Save to file
scraper.save_reviews(reviews, "raw_reviews.csv", format="csv")
```

### 2. Data Preprocessing

```python
from src.preprocessing import DataCleaner, TextProcessor
import pandas as pd

# Load raw data
df = pd.read_csv("raw_reviews.csv")

# Initialize processors
cleaner = DataCleaner(config)
text_processor = TextProcessor(config)

# Clean and process data
df_cleaned = cleaner.process_data(df)
df_processed = text_processor.add_advanced_features(df_cleaned)

# Save processed data
df_processed.to_csv("processed_reviews.csv", index=False)
```

### 3. Training AI Models

```python
from src.models import SentimentAnalyzer, RatingPredictor, ReviewClassifier

# Sentiment Analysis
sentiment_analyzer = SentimentAnalyzer(config)
sentiment_results = sentiment_analyzer.train_model(df)
sentiment_analyzer.save_model("sentiment_model.pkl")

# Rating Prediction
rating_predictor = RatingPredictor(config)
rating_results = rating_predictor.train_model(df)
rating_predictor.save_model("rating_model.pkl")

# Review Classification
classifier = ReviewClassifier(config)
classification_results = classifier.train_model(df)
classifier.save_model("classification_model.pkl")
```

## ⚙️ Configuration

The project uses a YAML configuration file (`config/config.yaml`) to manage settings:

```yaml
# Scraper Configuration
scraper:
  default_wait_time: 3
  max_reviews_per_location: 100
  output_format: "csv"
  chrome_options:
    - "--headless"
    - "--no-sandbox"

# Preprocessing Configuration
preprocessing:
  min_review_length: 10
  remove_duplicates: true
  languages_to_keep: ["en", "es"]
  sentiment_analysis: true

# Model Configuration
models:
  sentiment_model:
    type: "transformer"
    model_name: "cardiffnlp/twitter-roberta-base-sentiment-latest"
  
  classification_model:
    type: "sklearn"
    algorithm: "random_forest"
    test_size: 0.2
```

## 🤖 AI Models

### 1. Sentiment Analysis
- **Purpose**: Classify reviews as positive, negative, or neutral
- **Methods**: Traditional ML (Random Forest, Logistic Regression) or Transformer models
- **Output**: Sentiment labels and confidence scores

### 2. Rating Prediction
- **Purpose**: Predict star ratings (1-5) based on review text and features
- **Methods**: Random Forest, Gradient Boosting, Linear Regression
- **Output**: Predicted ratings with confidence intervals

### 3. Review Classification
- **Purpose**: Classify reviews into categories (food quality, service, ambiance, etc.)
- **Methods**: Multi-label classification using Random Forest
- **Output**: Category labels and probabilities

## 📊 Data Pipeline

```
Raw Reviews (Google Maps)
         ↓
    Data Cleaning
    - Remove duplicates
    - Filter by length/language
    - Text normalization
         ↓
   Text Processing
    - Tokenization
    - NER extraction
    - Feature engineering
         ↓
    Model Training
    - Sentiment analysis
    - Rating prediction
    - Category classification
         ↓
   Analysis Results
```

## 🎯 Model Performance

The models are evaluated using standard metrics:

- **Sentiment Analysis**: Accuracy, Precision, Recall, F1-Score
- **Rating Prediction**: RMSE, MAE, R² Score
- **Review Classification**: Multi-label Accuracy, Per-category F1-Score

Example results will be saved to `models/training_results.json`.

## 📁 Output Files

After running the pipeline, you'll find:

- `data/raw/scraped_reviews.csv` - Raw scraped reviews
- `data/processed/processed_reviews.csv` - Cleaned and processed data
- `data/processed/analyzed_reviews.csv` - Data with AI model predictions
- `models/*.pkl` - Trained model files
- `models/training_results.json` - Model performance metrics
- `logs/*.log` - Detailed execution logs

## 🔧 Customization

### Adding New Locations
Edit the locations list in `examples/scrape_reviews.py`:

```python
locations = [
    "Your Restaurant Name City",
    "Another Location",
    # Add more locations...
]
```

### Modifying Model Parameters
Update `config/config.yaml` to change model settings:

```yaml
models:
  sentiment_model:
    type: "traditional"  # or "transformer"
    algorithm: "random_forest"  # for traditional models
  
  rating_model:
    algorithm: "gradient_boosting"  # or "random_forest", "linear_regression"
    test_size: 0.3
```

### Adding New Features
Extend the text processing pipeline in `src/preprocessing/text_processor.py` to add custom features.

## 🐛 Troubleshooting

### Common Issues

1. **ChromeDriver not found**:
   - Download ChromeDriver and add to PATH
   - Or install via: `pip install webdriver-manager`

2. **Memory issues with large datasets**:
   - Reduce `max_reviews_per_location` in config
   - Process data in batches

3. **Model training fails**:
   - Check if processed data has required columns
   - Ensure sufficient data for training (>50 reviews recommended)

4. **Scraping blocked**:
   - Use VPN or proxy
   - Add delays between requests
   - Use different user agents

## 📈 Future Enhancements

- [ ] Add more review sources (Yelp, TripAdvisor, etc.)
- [ ] Implement deep learning models (BERT, GPT)
- [ ] Add real-time monitoring dashboard
- [ ] Include image analysis from reviews
- [ ] Add API endpoints for model serving
- [ ] Implement A/B testing framework

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Franz Castillo**

- GitHub: [@FranzCastillo](https://github.com/FranzCastillo)

## 🙏 Acknowledgments

- Google Maps for review data
- Hugging Face for transformer models
- scikit-learn for machine learning tools
- The open-source community for the amazing libraries used in this project