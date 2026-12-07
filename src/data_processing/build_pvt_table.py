import re
import csv
from pathlib import Path

dat_file = Path(r"C:\Users\Ojas\Desktop\PROJECTS\CMG Files\Combination Drive\Hetero_Combination_Drive.dat")
output_file = Path("data/inputs/pvt_table.csv")

lines = dat_file.read_text(errors="ignore").splitlines()

start = None
for i, line in enumerate(lines):
    if re.match(r"^\s*PVT\s+EG\s+1\b", line, re.IGNORECASE):
        start = i + 1
        break

if start is None:
    raise RuntimeError("Could not find PVT EG 1 in the DAT file.")

rows = []
started = False

for line in lines[start:]:
    line = line.strip()

    if not line or line.startswith("*"):
        continue

    values = line.split()

    try:
        numbers = [float(value.replace("D", "E").replace("d", "e")) for value in values]
    except ValueError:
        if started:
            break
        continue

    if len(numbers) >= 7:
        started = True
        pressure, rs, bo, eg = numbers[:4]
        if eg <= 0:
            raise ValueError(f"Invalid Eg value: {eg}")
        bg = 1.0 / eg
        rows.append([pressure, bo, rs, bg])
    elif started:
        break

if not rows:
    raise RuntimeError("No PVT rows were extracted. Check the DAT file format.")

output_file.parent.mkdir(parents=True, exist_ok=True)

with output_file.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Pressure_kPa", "Bo_rm3_sm3", "Rs_sm3_sm3", "Bg_rm3_sm3"])
    writer.writerows(rows)

print(f"Created: {output_file}")
print(f"Number of PVT rows: {len(rows)}")
print("First row:", rows[0])
print("Last row:", rows[-1])
