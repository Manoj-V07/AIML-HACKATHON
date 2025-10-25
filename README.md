# SafeTrack – Women Safety Risk Prediction Model

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-green)](https://lightgbm.readthedocs.io/)
[![SDG 5](https://img.shields.io/badge/SDG%205-Gender%20Equality-orange)](https://sdgs.un.org/goals/goal5)
[![SDG 11](https://img.shields.io/badge/SDG%2011-Sustainable%20Cities-yellow)](https://sdgs.un.org/goals/goal11)

## 📋 Overview

**SafeTrack** is a machine learning system that predicts safety risk levels (**Low**, **Medium**, **High**) for urban locations based on crime history, temporal patterns, and geospatial data. The model specifically focuses on **crimes against women** to support gender-sensitive urban safety planning.

**Domain:** Machine Learning – Geospatial Analytics  
**Target SDGs:** SDG 5 (Gender Equality), SDG 11 (Sustainable Cities and Communities)

---

## 🎯 Problem Statement

Build a classification model that:

- Predicts safety risk levels for locations using crime data
- Focuses on crimes affecting women
- Incorporates temporal patterns (time of day, day of week)
- Provides actionable risk scores for urban safety zones

---

## 📊 Dataset

**Dataset Used:** India Crime Dataset (40,162 records)  
**Source:** `archive/crime_dataset_india.csv`

### Key Features:

- ✅ **Victim Gender** (M/F/X) – Enables filtering for crimes against women
- ✅ **Date/Time of Occurrence** – Temporal features
- ✅ **City** – Geospatial zones (Indian cities: Mumbai, Delhi, Bangalore, Chennai, etc.)
- ✅ **Crime Description** – Offense types (SEXUAL ASSAULT, KIDNAPPING, ASSAULT, etc.)
- ✅ **Crime Domain** – Violent Crime, Other Crime, Fire Accident, Traffic Fatality
- ✅ **Weapon Used** – Risk factor indicator
- ✅ **Police Deployed** – Resource allocation data
- ✅ **Case Closed** – Investigation outcome

### Focus:

Dataset filtered to **crimes with female victims** to specifically address women's safety concerns.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Run Data Loading

```powershell
python src/data_loader.py
```

**Output:** `data/processed.csv` (cleaned data with female victims only)

### 3. Feature Engineering

```powershell
python src/pipeline.py
```

**Output:** `data/features.csv` (engineered features) + `models/feature_engineer.pkl`

### 4. Train Model

```powershell
python src/train.py
```

**Output:**

- `models/safety_risk_model.pkl` (trained LightGBM model)
- `output/test_predictions.csv`
- `output/feature_importance.csv`

### 5. Evaluate Model

```powershell
python src/evaluate.py
```

**Output:**

- `output/confusion_matrix.png`
- `output/feature_importance.png`
- `output/risk_distribution.png`
- `output/evaluation_report.txt`

### 6. Make Predictions

```powershell
python src/predict.py
```

**Output:** Demo predictions for various scenarios

---

## 📁 Project Structure

```
AIML-HACKATHON/
├── archive/
│   └── crime_dataset_india.csv      # Raw dataset (40K records)
├── data/
│   ├── processed.csv                 # Cleaned data (female victims)
│   └── features.csv                  # Feature-engineered data
├── models/
│   ├── safety_risk_model.pkl         # Trained LightGBM model
│   └── feature_engineer.pkl          # Feature transformer
├── output/
│   ├── confusion_matrix.png          # Model evaluation
│   ├── feature_importance.png        # Feature analysis
│   ├── risk_distribution.png         # Risk level distribution
│   ├── evaluation_report.txt         # Performance metrics
│   ├── test_predictions.csv          # Test set predictions
│   └── feature_importance.csv        # Feature rankings
├── src/
│   ├── data_loader.py                # Data loading & cleaning
│   ├── pipeline.py                   # Feature engineering
│   ├── train.py                      # Model training
│   ├── evaluate.py                   # Model evaluation
│   └── predict.py                    # Inference module
├── requirements.txt                  # Python dependencies
├── .gitignore
└── README.md
```

---

## 🔧 Technical Details

### Model Architecture

- **Algorithm:** LightGBM Gradient Boosting Classifier
- **Task:** Multi-class Classification (3 classes: Low, Medium, High)
- **Training Split:** 80% train, 20% test (stratified)
- **Validation:** 15% of training set for early stopping

### Features Engineered (20 features)

**Temporal Features:**

- Hour of day (0-23)
- Day of week (0-6)
- Month (1-12)
- Is weekend (binary)
- Is late night (22:00-05:00, binary)
- Time of day category (Night/Morning/Afternoon/Evening)

**Crime Features:**

- Crime type encoding
- Is high-risk crime (SEXUAL ASSAULT, KIDNAPPING, etc.)
- Is violent crime (binary)
- Weapon risk score (0-4)
- Crime domain encoding

**Location Features:**

- City encoding
- City crime count (crime density)
- City high-risk crime rate
- City-time zone crime count
- City-hour crime count

**Other Features:**

- Victim age
- Police deployed
- Case closed status

### Risk Level Labeling

Risk levels are assigned using a **composite risk score** based on:

- Crime type severity (high-risk crimes weighted 3x)
- Violence indicator (weighted 2x)
- Weapon risk (weighted 1.5x)
- Late night occurrence (weighted 1x)
- City risk rate (weighted 10x)
- Case resolution status

Final labels assigned using **quantile-based binning** (33rd/66th percentiles) to ensure balanced classes.

---

## 📈 Expected Performance

Based on the model architecture and dataset:

- **Accuracy:** ~75-85% (typical for multi-class crime prediction)
- **Metrics:** Precision, Recall, F1-Score per class
- **Feature Importance:** City-time patterns, crime type, temporal features

---

## 💡 Usage Examples

### Example 1: Predict Risk for a Specific Location and Time

```python
from src.predict import SafetyRiskPredictor

predictor = SafetyRiskPredictor()

result = predictor.predict_risk(
    city='Mumbai',
    date_time='2024-10-25 22:30',
    crime_type='SEXUAL ASSAULT'
)

print(f"Risk Level: {result['risk_level']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Probabilities: {result['probabilities']}")
```

**Output:**

```
Risk Level: High
Confidence: 78.5%
Probabilities: {'Low': 0.05, 'Medium': 0.17, 'High': 0.785}
```

### Example 2: Batch Predictions

```python
import pandas as pd

scenarios = pd.DataFrame([
    {'city': 'Delhi', 'date_time': '2024-10-25 14:00', 'crime_type': 'ASSAULT'},
    {'city': 'Bangalore', 'date_time': '2024-10-25 10:00', 'crime_type': 'FRAUD'},
])

results = predictor.predict_batch(scenarios)
print(results)
```

---

## ⚠️ Limitations and Ethical Considerations

1. **Data Quality:**

   - Model relies on reported crimes only (underreporting is common for gender-based violence)
   - Geographic coverage limited to Indian cities in the dataset
   - No lat/lon coordinates (uses city-level aggregation)

2. **Bias Concerns:**

   - Reporting rates vary by community, socioeconomic status, and trust in police
   - Historical data may reflect policing patterns rather than true crime prevalence
   - Model should NOT be used for predictive policing or surveillance

3. **Appropriate Use Cases:**

   - ✅ Urban safety planning and resource allocation
   - ✅ Community awareness and education
   - ✅ Policy research and analysis
   - ❌ Individual profiling or targeting
   - ❌ Automated law enforcement decisions

4. **Recommendations:**
   - Always present predictions with uncertainty estimates
   - Supplement with qualitative community input
   - Regular model audits for fairness
   - Transparent communication about limitations

---

## 🛠️ Dependencies

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
lightgbm>=4.0.0
imbalanced-learn>=0.11.0
joblib>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## 📝 License

This project is developed for educational and hackathon purposes. Please use responsibly and ethically.

---

## 🤝 Contributing

For hackathon collaboration:

1. Focus on improving feature engineering
2. Experiment with additional data sources
3. Enhance visualizations and interpretability
4. Add more comprehensive ethical guidelines

---

## 📧 Contact

For questions or collaboration:

- Repository: [Manoj-V07/AIML-HACKATHON](https://github.com/Manoj-V07/AIML-HACKATHON)

---

## 🏆 Hackathon Deliverables

✅ **Classification Model:** LightGBM multi-class classifier  
✅ **Risk Scores:** Low/Medium/High predictions with probabilities  
✅ **Geospatial Analysis:** City-level risk aggregation  
✅ **Temporal Patterns:** Time-of-day and day-of-week features  
✅ **Women-Focused:** Filtered dataset for crimes against women  
✅ **Evaluation:** Comprehensive metrics and visualizations  
✅ **Inference Module:** Production-ready prediction API

---

**Built for:** AIML Hackathon – Women Safety Risk Prediction  
**Aligned with:** SDG 5 (Gender Equality) & SDG 11 (Sustainable Cities)
