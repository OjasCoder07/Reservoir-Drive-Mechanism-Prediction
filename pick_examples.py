import joblib, pandas as pd

CSV = "data/raw/reservoir_drive_dataset__best.csv"   # <- your training dataset
LABEL = "Drive_Mechanism"                        # <- name of the label column

model = joblib.load("models/random_forest_model.pkl")
le = joblib.load("models/label_encoder.pkl")

features = ["Porosity", "Permeability_mD", "Initial_Pressure_psi",
            "Reservoir_Temperature_C", "Water_Saturation", "Gas_Saturation",
            "Oil_Saturation", "Oil_Viscosity_cP", "Initial_GOR_scf_STB",
            "Oil_FVF", "Rock_Compressibility", "Bubble_Point_Pressure_psi"]
names = ["porosity", "permeability", "pressure", "temperature", "water_sat",
         "gas_sat", "oil_sat", "oil_viscosity", "gor", "bo", "rock_comp",
         "bubble_point"]
keys = {"Water Drive": "water", "Solution Gas Drive": "solution_gas",
        "Gas Cap Drive": "gas_cap", "Combination Drive": "combination"}

df = pd.read_csv(CSV)
proba = model.predict_proba(df[features])
pred = le.inverse_transform(proba.argmax(axis=1))

for cls, key in keys.items():
    ok = (df[LABEL] == cls) & (pred == cls)
    if not ok.any():
        print(f"# no correctly classified {cls} rows"); continue
    i = proba[ok.values, list(le.classes_).index(cls)].argmax()
    row = df[ok].iloc[i]
    vals = {n: float(f"{row[f]:.4g}") for n, f in zip(names, features)}
    print(f'    "{key}": {vals},   # model confidence {proba[ok.values][i].max():.0%}')