# Smart Crop Recommendation System

Streamlit web app that recommends one of 22 crops from 7 soil/environment inputs
(N, P, K, temperature, humidity, pH, rainfall) using the project's trained
Random Forest (`RandomForestClassifier(n_estimators=100, random_state=42)`).

## Install and run
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
The trained model (`random_forest_model.pkl`) and the evaluation results
(`model_metadata.json`) are already included, so the app starts instantly and never retrains.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (4 pages) |
| `model.py` | Loads the model, predicts, and (`python model.py`) re-creates the notebook pipeline |
| `random_forest_model.pkl` | Trained Random Forest, feature order `N, P, K, temperature, humidity, ph, rainfall` |
| `model_metadata.json` | Test metrics for KNN / Decision Tree / Random Forest, classes, dataset ranges |
| `Crop_recommendation.csv` | Original dataset (2200 rows) |
| `Crop_Recommendation_Final_Comparison.ipynb` | Original notebook (unchanged) |
| `assets/` | Logo and hero illustration |

## Re-creating the model (optional)
`python model.py` repeats the notebook steps (75/25 stratified split, `random_state=42`, KNN with scaling and k from
5-fold CV, Decision Tree `max_depth=15`, Random Forest on unscaled features), then rewrites the `.pkl` and `.json`.
Use the same scikit-learn version as your Colab session if you want a bit-identical model file.

## Notes
* No scaler is applied to Random Forest (as in the notebook).
* Hard validation covers only physical limits (negative values, humidity > 100 %, pH outside 0–14). Values outside the
  dataset's min–max range trigger a warning instead of an error.
* The "model score" shown with a result is the share of trees voting for a crop, not a guarantee of real-world success.
