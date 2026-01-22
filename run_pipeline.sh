#!/bin/bash

# Define colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}=== AI Network Guardian: Automation Pipeline ===${NC}"

# 1. Check for Python Dependencies
echo -e "${GREEN}[1/4] Checking dependencies...${NC}"
pip install nfstream pandas scikit-learn joblib matplotlib seaborn > /dev/null 2>&1

# 2. Dataset Generation
if [ -d "./captures" ]; then
    echo -e "${GREEN}[2/4] PCAP files found. Generating dataset...${NC}"
    python3 dataset_generator.py
else
    echo -e "${BLUE}No 'captures' folder found. Skipping dataset generation...${NC}"
fi

# 3. Model Training
if [ -f "training_data.csv" ]; then
    echo -e "${GREEN}[3/4] Training and tuning model...${NC}"
    python3 train_model.py
else
    echo "Error: training_data.csv not found!"
    exit 1
fi

# 4. Live Deployment
echo -e "${GREEN}[4/4] Starting Live Detection Daemon...${NC}"
# Note: Root is usually required for network sniffing
sudo python3 network_guardian.py