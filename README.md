# Sahm
Sentiment (positive / neutral / negative) of French financial news about BVMT-listed companies.

## Setup
    pip install -r requirements.txt

## Run
    python src/data/scrape_africanmanager.py
    python -m src.data.prepare
    python -m src.data.weak_dataset
    python -m src.models.baseline
    python -m src.models.transformer                      # GPU
    python -m src.models.transformer --no-class-weights
    python -m src.evaluation.evaluate
    python app/app.py

Train/validation labels come from keyword rules. Test labels (URL and label only) are in data/test_labels.csv. ilboursa data was collected with src/data/scrape_ilboursa.py.
