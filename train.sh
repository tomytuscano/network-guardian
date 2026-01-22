#!/bin/bash

# Train the network traffic classification model

set -e

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}=== Network Traffic Model Training ===${NC}"

# Check for training data
if [ ! -f "training_data.csv" ]; then
    echo -e "${RED}Error: training_data.csv not found.${NC}"
    echo "Run dataset_generator.py first to generate training data from PCAPs."
    exit 1
fi

# Check dependencies
echo "Checking dependencies..."
pip install pandas scikit-learn joblib numpy --quiet

# Run training
echo "Starting model training..."
python3 train_model.py

echo -e "${GREEN}Training complete!${NC}"
