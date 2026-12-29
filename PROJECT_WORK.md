# SAHM: project work summary

Sentiment analysis (positive, neutral, negative) of French financial news about companies listed on the Tunis Stock Exchange.

## 1. Data
- 2,129 French articles after removing duplicates: 1,683 from African Manager, 446 from ilboursa. No Arabic.
- Training (490: 329 positive, 110 negative, 51 neutral) and validation (87): automatic keyword-rule labels on headlines.
- Test (46): labelled by hand, one annotator, no agreement score.

## 2. Method
| Step | File |
|---|---|
| Collection | `src/data/scrape_africanmanager.py`, `src/data/scrape_ilboursa.py` |
| Cleaning and deduplication | `src/data/prepare.py` |
| Automatic labels and split | `src/data/weak_dataset.py` |
| Preprocessing (spaCy lemmas, negations kept) | `src/preprocessing/text.py` |
| TF-IDF with Logistic Regression and SVM, 5-fold CV | `src/models/baseline.py` |
| XLM-RoBERTa fine-tuning (256 tokens, 3 epochs, lr 2e-5, batch 16, seed 42) | `src/models/transformer.py` |
| Exploratory analysis | `eda.py`, `reports/eda/` |
| Explanations (LIME) | `src/evaluation/explain.py` |
| Application | `app/app.py` |

## 3. Test results (46 articles)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| XLM-R, class weights | 0.413 | 0.363 |
| Logistic Regression | 0.326 | 0.207 |
| SVM | 0.326 | 0.203 |
| XLM-R, no class weights (predicts only positive) | 0.435 | 0.202 |

## 4. Application
Headline analysis with word highlighting, batch analysis, bank news dashboard, day and night modes.
The application uses Logistic Regression because it runs on a laptop. It is not the best-scoring model.

## 5. Limitations
- Several test labels contradict the labelling guide, so the scores are not reliable.
- Validation only measures agreement with the keyword rules, and the input includes the headline that produced the label.
- Models were trained on title plus article, while the application often receives a headline only.
- The dashboard counts predictions of a weak model, including on articles used in training. It is not a financial ranking.

## 6. Running the project
    pip install -r requirements.txt
    python -m src.data.prepare
    python -m src.data.weak_dataset
    python -m src.models.baseline
    python app/app.py

Article text and trained models are not in the repository, so the articles must be collected first.

## 7. AI assistance
- Claude (Anthropic): AI assistant for application code and design, project review and documentation, including this summary.
- ChatGPT (OpenAI): project review, design mockups and the two pictures in the application.

## 8. Git history
| Date | Commit | Message |
|---|---|---|
| 2026-12-28 | 2bb6e97 | Add data collection, preprocessing and model code |
| 2026-12-28 | 9ce419e | Add notebooks, results and demo app |
| 2026-12-28 | 34413e1 | Add data sample and labelling tool |
| 2026-12-28 | 3084a88 | Add missing model code and test labels, remove LIME pages |
| 2026-12-28 | e51ba28 | Add training notebook with outputs |
| 2026-12-28 | 67f47bf | Re-check test labels, add per-class metrics and EDA script |
| 2026-12-28 | eae38a4 | Add EDA figures, labelling tools and README with limitations |
| 2026-12-29 | 86be7a8 | Update Gradio app: LIME, list analysis, news dashboard |
| 2026-12-29 | 895529b | Redesign SAHM app: sidebar, dashboard, day/night mode |
