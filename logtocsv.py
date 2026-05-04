import csv
from pathlib import Path

def zeek_conn_to_csv(input_file, output_file):
    fields = None
    rows = []

    with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:

            line = line.strip()

            # extract column names
            if line.startswith("#fields"):
                fields = line.split("\t")[1:]
                continue

            # skip metadata lines
            if line.startswith("#"):
                continue

            if not line:
                continue

            values = line.split("\t")

            if fields and len(values) == len(fields):
                rows.append(values)

    if not fields:
        raise RuntimeError("No #fields line found in Zeek log")

    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)

    print(f"Converted {len(rows)} rows → {output_file}")


if __name__ == "__main__":

    input_file = "conn.log"
    output_file = "test_conn.csv"

    zeek_conn_to_csv(input_file, output_file)