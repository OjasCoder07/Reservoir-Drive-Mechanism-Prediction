import pandas as pd

comb = pd.read_csv("data/raw/combination_drive_production.csv")
gascap = pd.read_csv("data/raw/gas_cap_drive_production.csv")
solution = pd.read_csv("data/raw/solution_gas_drive_production.csv")
water = pd.read_csv("data/raw/water_drive_production.csv")

datasets = {
    "Combination": comb,
    "Gas Cap": gascap,
    "Solution Gas": solution,
    "Water": water
}

for name, df in datasets.items():
    print("="*60)
    print(name)
    print(df.info())
    print(df.describe())

df["Reservoir_Pressure_psi"] = (
    df["Reservoir_Pressure_psi"]
      .cummin()
)

for name, df in datasets.items():
    print(name)
    print(df.isnull().sum())
    print()

for name, df in datasets.items():
    print(name, "duplicates:", df.duplicated().sum())

for name, df in datasets.items():

    print("\n",name)

    print("Pressure decreasing:",
          df["Reservoir_Pressure_psi"].is_monotonic_decreasing)

    print("Cumulative Oil increasing:",
          df["Cumulative_Oil_STB"].is_monotonic_increasing)

    print("Cumulative Gas increasing:",
          df["Cumulative_Gas_scf"].is_monotonic_increasing)

    print("Cumulative Water increasing:",
          df["Cumulative_Water_STB"].is_monotonic_increasing)
    
print("\nPressure Difference Statistics")
print(df["Reservoir_Pressure_psi"].diff().describe())

print("\nNumber of Pressure Increases")
print((df["Reservoir_Pressure_psi"].diff() > 0).sum())

import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

for name, df in datasets.items():
    plt.plot(df["Water_Cut"],
             df["Reservoir_Pressure_psi"],
             label=name)

plt.title("Pressure Comparison")
plt.xlabel("Time (Days)")
plt.ylabel("Pressure (psi)")
plt.legend()
plt.grid(True)

plt.show()