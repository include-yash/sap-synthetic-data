#!/usr/bin/env python3
"""
Generate Biased Data Script.
Creates a biased CSV file for the bias mitigation pipeline.
"""

import pandas as pd
import numpy as np
import os
from utils import load_data

def generate_biased_csv(output_path: str = "biased_loan_data.csv"):
    """
    Generate biased loan approval data and save to CSV.
    
    Args:
        output_path: Path to save the CSV file
    """
    print("🔧 Generating biased loan approval data...")
    
    # Use the existing load_data function from utils
    df = load_data()
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"✅ Biased data saved to: {output_path}")
    print(f"📊 Dataset shape: {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")
    
    # Show basic statistics
    print("\n📈 Basic Statistics:")
    print(f"Target distribution:")
    print(df['loan_status'].value_counts(normalize=True))
    
    print(f"\nGender distribution:")
    print(df['gender'].value_counts(normalize=True))
    
    print(f"\nEducation distribution:")
    print(df['education'].value_counts(normalize=True))
    
    return df

def main():
    """Main function."""
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Generate biased data
    output_path = "data/biased_loan_data.csv"
    df = generate_biased_csv(output_path)
    
    print(f"\n🎯 Biased data ready for pipeline!")
    print(f"Run the pipeline with: python run_pipeline.py --data-path {output_path}")

if __name__ == "__main__":
    main() 