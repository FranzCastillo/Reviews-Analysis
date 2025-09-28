"""
Configuration Loader

This module provides functionality to load and manage configuration files.
"""

import yaml
import os
from typing import Dict, Any


class ConfigLoader:
    """
    A class for loading and managing configuration files.
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the config loader.
        
        Args:
            config_path: Path to the configuration file
        """
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
        
        self.config_path = config_path
        self.config = self.load_config()
        
    def load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Returns:
            Dictionary containing configuration data
        """
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except FileNotFoundError:
            print(f"Configuration file not found: {self.config_path}")
            return {}
        except yaml.YAMLError as e:
            print(f"Error parsing YAML file: {e}")
            return {}
            
    def get(self, key: str, default=None):
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
                
        return value
        
    def get_scraper_config(self) -> Dict:
        """Get scraper configuration."""
        return self.get('scraper', {})
        
    def get_preprocessing_config(self) -> Dict:
        """Get preprocessing configuration.""" 
        return self.get('preprocessing', {})
        
    def get_models_config(self) -> Dict:
        """Get models configuration."""
        return self.get('models', {})
        
    def get_paths_config(self) -> Dict:
        """Get file paths configuration."""
        return self.get('paths', {})