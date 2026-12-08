# Crop Yield Prediction with Deep Learning: DNN vs TabNet

Individual assignment for **Optimisation and Deep Learning (CT118-3-3-ODL)** at Asia Pacific University, by Abdallah Yahia.

This project predicts crop yield (tons per hectare) from soil, weather and farming-practice data. It builds two deep learning models, a DNN and TabNet, compares them, tunes the winner, and explains what the final model relies on.

![Grouped permutation feature importance of the tuned DNN](Images/Grouped%20Permutation%20Feature%20Importance.png)

*Grouped permutation feature importance of the tuned DNN. Crop_Type dominates the prediction, followed by smaller but real contributions from Fertilizer_Used, Rainfall and Soil_Moisture.*

## Problem

Crop production depends on non-linear interactions between farming practices (fertilizer and pesticide use), soil properties and climate. Traditional forecasting models struggle to capture these interactions precisely, which makes decisions about fertilization, irrigation and risk management harder to optimize. Accurate yield prediction supports farmers' resource allocation as well as policymakers' supply management and insurance planning, and its importance is growing with climate change and population growth.

## Approach

Two deep learning models are fitted on tabular agricultural data. The better-performing one is then hyperparameter-tuned.

- **Dataset:** [Smart Crop Recommendation Dataset](https://www.kaggle.com/datasets/miadul/smart-crop-recommendation-dataset) (Kaggle), originally attributed to World Bank Open Data and FAO. It has 10,000 rows and 20 columns: 19 predictors covering soil, weather, farming practice and context, plus the target `Crop_Yield_ton_per_hectare`. The file is `Data/crop-yield.csv`.
- **EDA:** Checked data quality, the target distribution, outliers and per-crop behavior. Yield is driven mainly by crop type, with fertilizer use, rainfall, soil moisture, N, K and wind speed adding real secondary signal.
- **Preprocessing:** One-hot encoded the five categorical features (20 to 37 columns including the target, 36 features after separating it). StandardScaler was applied to numerical features for the DNN only; TabNet uses unscaled features. Both models share an identical 70/15/15 train/validation/test split (`random_state=42`) for a fair comparison.
- **Models:**
  - **DNN** (baseline): feed-forward network trained with Adam and MSE loss, early stopping on validation loss.
  - **TabNet:** attention-based architecture built for tabular data (`n_d=8`, `n_a=8`, `n_steps=3`, `gamma=1.3`), early stopping on validation RMSE.
- **Tuning:** Keras Tuner RandomSearch (20 trials, minimizing `val_loss`) over the number of hidden layers, units per layer, learning rate and dropout.
- **Evaluation:** R², MAE and RMSE on the held-out test set, followed by grouped permutation importance on the final model.

## Results

Test-set performance:

| Model | RMSE | MAE | R² |
| --- | --- | --- | --- |
| Basic DNN | 1.1212 | 0.8964 | 0.9978 |
| Basic TabNet | 1.2459 | 0.9868 | 0.9973 |
| **Tuned DNN** | **1.0778** | **0.8588** | **0.9980** |

- The basic DNN outperformed basic TabNet on all three metrics, and its training was also more stable, so the DNN was chosen for tuning.
- Tuning found a smaller configuration: **1 hidden layer, 16 units, dropout 0.0, learning rate ≈ 0.000287**.
- Compared with the basic DNN, the tuned DNN improved MAE by 4.20% and RMSE by 3.87%. Compared with basic TabNet, MAE and RMSE both dropped by about 13%.
- Grouped permutation importance confirmed the EDA: Crop_Type dominates (about 32 tons per hectare RMSE increase when permuted), followed by Fertilizer_Used, Rainfall and Soil_Moisture. The remaining features contribute little to no predictive power.
- The three models perform similarly in R² because once a model learns the Crop_Type split it captures most of the explainable variance. The gains from tuning come from adjusting within each crop band using the weaker secondary signals.

![Basic vs tuned DNN comparison](Images/Comparison%20of%20basic%20vs%20tuned%20DNN.png)

### Comparison with the literature

The results are consistent with the reviewed papers, in which deep learning and classical models often perform similarly on tabular agricultural data (Richetti et al., 2023) and in which tuned DL models perform strongly on tabular data (Venkateswara & Padmanaban, 2025). The tuned DNN also scores higher R² than the TabNet crop yield study on Saudi Arabian data (Islam et al., 2025), although the datasets differ.

### Future work

- Tune TabNet as well, since only the better basic model was tuned here.
- Engineer Crop_Type interaction features (for example crop type × fertilizer used).
- Ensemble the DNN and TabNet.

## Repository structure

```
crop-yield-prediction/
├── Data/            # crop-yield.csv plus the processed train/val/test splits (DNN and TabNet versions)
├── Images/          # Plots used in the report and this README
├── Models/          # Saved models and scaler
│   ├── basic_dnn.keras
│   ├── basic_tabnet.zip
│   ├── final_tuned_dnn.keras
│   └── dnn_scaler.pkl
├── Notebooks/
│   ├── 1.EDA.ipynb
│   ├── 2.Preprocessing.ipynb
│   ├── 3.ModelBuilding.ipynb
│   └── tuner_results/   # Keras Tuner search output
└── requirements.txt
```

## How to run

**Requirements:** Python 3.12

1. Clone the repository and move into it:

   ```bash
   git clone <repository-url>
   cd crop-yield-prediction
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Open the notebooks in Jupyter or VS Code and run them **in order**, each from top to bottom:

   | Order | Notebook | Purpose |
   | --- | --- | --- |
   | 1 | `Notebooks/1.EDA.ipynb` | Exploratory data analysis |
   | 2 | `Notebooks/2.Preprocessing.ipynb` | Encoding, scaling, feature/target separation and splitting; writes the processed CSVs to `Data/` |
   | 3 | `Notebooks/3.ModelBuilding.ipynb` | Builds and trains the DNN and TabNet, tunes the DNN, evaluates the models and computes feature importance |

The processed splits and trained models are already included in `Data/` and `Models/`, so you can also start directly from notebook 3.

## Reference dataset

Miadul. *Smart Crop Recommendation Dataset*. Kaggle. https://www.kaggle.com/datasets/miadul/smart-crop-recommendation-dataset
