from pathlib import Path
import pandas as pd

BASE_DIR = Path("data/cmg_results")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DRIVE_FOLDERS = {
    "water_drive": "Water Drive",
    "gas_cap_drive": "Gas Cap Drive",
    "solution_gas_drive": "Solution Gas Drive",
    "combination_drive": "Combination Drive",
}

FILE_PREFIXES = {
    "water_drive": "Water",
    "gas_cap_drive": "GasCap",
    "solution_gas_drive": "SolutionGas",
    "combination_drive": "Combination",
}

VARIABLES = {
    "OilRate": "oil_rate_m3_day",
    "WaterCut": "water_cut",
    "GasRate": "gas_rate_m3_day",
    "GOR": "gor_m3_m3",
    "BHP": "bhp_kpa",
}


def read_cmg_excel(file_path, drive, variable):
    """Read a CMG Excel export whose actual headers are on row 3."""

    df = pd.read_excel(file_path, header=2)

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    # Find the date column.
    date_col = next(
        (c for c in df.columns if c.lower() == "date"),
        None
    )

    if date_col is None:
        raise ValueError(
            f"No Date column found in {file_path.name}. "
            f"Columns: {df.columns.tolist()}"
        )

    # The final column contains the exported variable.
    value_col = df.columns[-1]

    output = pd.DataFrame({
        "date": pd.to_datetime(df[date_col], errors="coerce"),
        "drive_mechanism": drive,
        "variable": variable,
        "value": pd.to_numeric(df[value_col], errors="coerce"),
    })

    output = output.dropna(subset=["date", "value"])

    return output


def main():
    all_data = []

    for drive, folder_name in DRIVE_FOLDERS.items():
        folder = BASE_DIR / folder_name

        if not folder.exists():
            # Also support folders named using lowercase labels.
            folder = BASE_DIR / drive

        if not folder.exists():
            print(f"WARNING: Folder not found: {folder}")
            continue

        print(f"\nProcessing: {drive}")

        prefix = FILE_PREFIXES[drive]

        for file_path in sorted(folder.glob("*.xlsx")):
            filename = file_path.stem.lower()

            variable = next(
                (
                    key for key in VARIABLES
                    if key.lower() in filename
                ),
                None
            )

            if variable is None:
                print(f"Skipping unrecognized file: {file_path.name}")
                continue

            try:
                data = read_cmg_excel(
                    file_path,
                    drive,
                    VARIABLES[variable]
                )

                all_data.append(data)

                print(
                    f"  {file_path.name}: "
                    f"{len(data)} valid records"
                )

            except Exception as error:
                print(f"  ERROR: {file_path.name}: {error}")

    if not all_data:
        print("\nNo data was processed. Check folder paths and filenames.")
        return

    result = pd.concat(all_data, ignore_index=True)

    output_file = OUTPUT_DIR / "cmg_production_timeseries.csv"
    result.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print(f"Total records: {len(result)}")
    print(f"Drive mechanisms: {result['drive_mechanism'].nunique()}")
    print(f"Variables: {sorted(result['variable'].unique())}")
    print(f"Output saved to: {output_file}")
    print("=" * 60)

    print("\nPreview:")
    print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    main()