# Sahm
Sentiment analysis (positive / neutral / negative) of French financial news about companies listed on the Tunis stock exchange (BVMT).

## Objectives
Build a French news corpus, compare TF-IDF baselines with XLM-RoBERTa, and explain predictions with LIME in a local demo.

## Data
2,129 French articles: 1,683 from African Manager and 446 from ilboursa. No Arabic data was used.
Median length is 226 words. Figures are in `reports/eda/`.

| Split | Negative | Neutral | Positive | Labels |
|---|---|---|---|---|
| Train (490) | 110 | 51 | 329 | keyword rules on headlines |
| Validation (87) | 20 | 9 | 58 | keyword rules on headlines |
| Test (46) | 12 | 14 | 20 | manual, one annotator |

## Method
- TF-IDF: word 1-2 grams (11,001 features) and character 3-5 grams (25,441 features), `min_df=2`, on lemmatized text.
- Logistic Regression and linear SVM, `C` and class weight compared with 5-fold cross-validation.
- `xlm-roberta-base`, 256 tokens, 3 epochs, learning rate 2e-5, batch size 16, seed 42, with and without class weights.

## Results (test, 46 articles)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| XLM-R, class weights | 0.413 | 0.363 |
| Logistic Regression | 0.326 | 0.207 |
| Linear SVM | 0.326 | 0.203 |
| XLM-R, no class weights (predicts only positive) | 0.435 | 0.202 |

**These scores are not reliable.** A review found several test labels that contradict the labelling guide, and market-wide articles that the guide says to skip. No inter-annotator agreement was measured. Confusion matrices are in `reports/`.

## Limitations
- Training and validation labels are automatic, and the model input includes the headline that produced the label. Validation scores (about 0.8) measure agreement with the rules, not real accuracy.
- The test set is small, imbalanced and unreliably labelled.
- Models were trained on title and article text, while the demo is often given a headline only.
- French only. The system does not predict stock prices and is not production-ready.

## Installation
    pip install -r requirements.txt

## Run
Article text is not included in the repository, so it must be collected first. Websites change, so the corpus may differ.

    python src/data/scrape_africanmanager.py
    python src/data/scrape_ilboursa.py
    python src/data/reparse_ilboursa.py
    python -m src.data.prepare
    python -m src.data.weak_dataset
    python -m src.models.baseline
    python -m src.models.transformer                      # GPU
    python -m src.models.transformer --no-class-weights   # GPU
    python eda.py

## Demo
    python app/app.py

It uses Logistic Regression, a lightweight model that runs on a laptop. It is not the best-scoring model on the test set.

## Data sources and terms of use
Articles come from africanmanager.com and ilboursa.com. The sites' terms of use have not been checked. Full article text is not redistributed.
## Team contributions
Group project by Fatma Zahouani, Roua Abichou and Manattollah Sboui.

## AI assistance
Claude (Anthropic): AI assistant for application code and design, project review and documentation. ChatGPT (OpenAI): project review, design mockups and the two pictures in the application.

## Second test labelling (AI-made)
The 46 test articles were relabelled by an AI assistant (Claude) from headlines and URLs. These labels are not manual, not blind and not validated. 9 articles were skipped and 27 labels differ from the original ones (skips included). Results for both label sets are in reports/v2/results_test_v2.csv.
