# Reservoir Drive Mechanism Prediction

An ML-based approach to identifying reservoir drive mechanisms using reservoir properties, supported by production-data analysis and engineering validation methods.

## 1. Project Overview

Reservoir drive mechanisms determine how hydrocarbons are produced from a reservoir. Identifying the dominant drive mechanism is important for understanding reservoir behaviour and making appropriate production decisions.

This project develops a machine learning-based application to predict four major reservoir drive mechanisms:

- Water Drive
- Gas Cap Drive
- Solution Gas Drive
- Combination Drive

The ML prediction is supported by two additional engineering-based validation approaches:

1. **Jamalbayli Index:** Evaluates reservoir drive behaviour using pressure and production data, subject to the method's applicability requirements.
2. **Production Trend Diagnostic:** Independently analyses production trends to identify evidence associated with different drive mechanisms.

The project also incorporates CMG simulation results to study reservoir behaviour under different drive mechanisms.

## 2. Project Objectives

- Develop a machine learning model to classify reservoir drive mechanisms.
- Study the relationship between reservoir properties and drive mechanisms.
- Incorporate CMG simulation data for production behaviour analysis.
- Implement the Jamalbayli Index where its underlying assumptions are satisfied.
- Develop an independent production trend diagnostic.
- Build an interactive application to bring prediction and validation results together.

## 3. Methodology

### A. Machine Learning Prediction

A Random Forest Classifier is used to predict the reservoir drive mechanism based on 12 input features:

| Feature | Description |
|---|---|
| Porosity | Reservoir porosity |
| Permeability_mD | Reservoir permeability |
| Initial_Pressure_psi | Initial reservoir pressure |
| Reservoir_Temperature_C | Reservoir temperature |
| Water_Saturation | Initial water saturation |
| Gas_Saturation | Initial gas saturation |
| Oil_Saturation | Initial oil saturation |
| Oil_Viscosity_cP | Oil viscosity |
| Initial_GOR_scf_STB | Initial gas-oil ratio |
| Oil_FVF | Oil formation volume factor |
| Rock_Compressibility | Rock compressibility |
| Bubble_Point_Pressure_psi | Bubble-point pressure |

The model uses 500 decision trees and produces a predicted drive mechanism along with class probabilities.

The model was trained using a synthetic dataset containing approximately 20,000 records across four drive mechanism classes.

**Important:** The dataset is synthetic and the model's performance should not be interpreted as proof of accuracy on real reservoir field data.

### B. CMG Simulation

CMG simulation cases were developed for four reservoir drive mechanisms using heterogeneous reservoir models.

The simulation outputs include:

- Average Reservoir Pressure
- Bottom-Hole Pressure (BHP)
- Gas-Oil Ratio (GOR)
- Gas Production Rate
- Oil Production Rate
- Water Cut

These outputs are processed to examine the production behaviour of each drive mechanism.

### C. Jamalbayli Index Validation

The Jamalbayli method is implemented to evaluate reservoir drive behaviour using pressure and production information.

The implementation checks the applicability requirements before performing the calculation. In particular, cases involving initial free gas may not satisfy the assumptions required by the method.

The application reports the applicability status and calculated results rather than forcing a classification when the method cannot reliably be applied.

### D. Production Trend Diagnostic

A separate production diagnostic analyses available production history to identify evidence of different reservoir drive mechanisms.

It considers trends such as:

- Reservoir pressure behaviour
- Gas-Oil Ratio (GOR)
- Water Cut
- Production trends over time

This diagnostic operates independently of the Jamalbayli Index. Therefore, production analysis can still be performed when the Jamalbayli method is not applicable.

## 4. Application Workflow

The Streamlit application provides two main workflows.

### Workflow 1: ML Prediction and Validation

1. Enter the 12 reservoir input parameters.
2. Obtain the ML-predicted drive mechanism and class probabilities.
3. Optionally upload production history and PVT data.
4. Evaluate Jamalbayli applicability and results.
5. Run the independent production trend diagnostic.
6. Compare the prediction with the available engineering validation results.

### Workflow 2: Standalone Production Data Analysis

1. Upload production history.
2. Provide the required PVT data and case metadata.
3. Run the production trend diagnostic.
4. Evaluate the Jamalbayli Index if its assumptions are satisfied.

This workflow does not require ML prediction inputs.

## 5. Key Results

### Machine Learning

- Model: Random Forest Classifier
- Number of trees: 500
- Dataset: Approximately 20,000 synthetic records
- Number of classes: 4
- Test accuracy: Approximately 79.95%

The model's training accuracy was higher than its test accuracy, indicating potential overfitting. Its performance therefore requires further evaluation using independent and representative field datasets.

### Jamalbayli Validation

The following results were obtained from the implemented CMG cases:

| Drive Mechanism | Jamalbayli Result |
|---|---|
| Water Drive | Active waterdrive |
| Gas Cap Drive | Not applicable due to initial free gas |
| Solution Gas Drive | Inconclusive; multiple classifications possible |
| Combination Drive | Not applicable due to initial free gas |

The results demonstrate why checking the applicability of an engineering method is important before interpreting its output.

## 6. Technology Stack

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Application Interface:** Streamlit
- **Model Storage:** Joblib
- **Reservoir Simulation:** CMG
- **Testing:** Pytest

## 7. Project Structure

```text
Reservoir_Drive_Mechanism_Prediction/
│
├── app/
│   ├── app.py
│   └── ui_helpers.py
│
├── data/
│   ├── cmg_results/
│   ├── inputs/
│   ├── processed/
│   └── raw/
│
├── models/
│   ├── label_encoder.pkl
│   └── random_forest_model.pkl
│
├── notebooks/
│   └── Reservoir_Drive_Mechanism.ipynb
│
├── src/
│   ├── analysis/
│   ├── data_processing/
│   ├── prediction/
│   └── validation/
│
├── tests/
│   ├── data/
│   ├── test_app_logic.py
│   ├── test_jamalbayli.py
│   ├── test_production_diagnostic.py
│   └── test_ui_helpers.py
│
├── requirements.txt
├── pick_examples.py
└── README.md
```

## 8. Installation and Setup

### Prerequisites

- Python
- Git
- Git LFS

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Reservoir_Drive_Mechanism_Prediction
```

### Step 2: Install Git LFS

If Git LFS is not already installed:

```bash
git lfs install
git lfs pull
```

This retrieves the trained model files stored using Git LFS.

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

From the project root directory:

```bash
python -m streamlit run app/app.py
```

The application will open in your default browser.

## 9. Running Tests

The project includes tests for application logic, UI helpers, Jamalbayli calculations, and production diagnostics.

Run the test suite using:

```bash
pytest
```

## 10. Limitations and Future Scope

The current implementation is a project-level prototype and has several limitations:

- The ML model is trained on synthetic data rather than a large, representative field dataset.
- Model performance needs to be evaluated on independent real-world reservoir data.
- The Jamalbayli method is applicable only when its underlying assumptions are satisfied.
- Production trend interpretation depends on the quality and availability of production data.
- Further calibration and validation are required before considering field deployment.

Potential future improvements include:

- Training and testing with real reservoir datasets.
- Improving model generalisation across different reservoir conditions.
- Incorporating additional reservoir and fluid properties.
- Expanding production diagnostics and uncertainty analysis.
- Integrating additional simulation cases.

## 11. Disclaimer

This project is intended for academic and research purposes. Its predictions and diagnostic outputs should not be treated as definitive reservoir engineering decisions or substitutes for comprehensive reservoir studies.
