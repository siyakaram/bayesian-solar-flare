import pandas as pd

# 1. Read the raw file (tab-separated, header line: t    s)
df = pd.read_csv("flare_raw.txt", sep=r"\s+")

# At this point, columns are probably ['t', 's']
print("Columns in raw file:", df.columns.tolist())
print(df.head())

# 2. Rename second column to 'ydata' for clarity
# If your second column is named 's', this will work:
if "s" in df.columns:
    df = df.rename(columns={"s": "ydata"})
else:
    # Fallback: just rename the second column generically
    second_col = df.columns[1]
    df = df.rename(columns={second_col: "ydata"})

# 3. Save to CSV with desired name
df.to_csv("flare_data.csv", index=False)

print("Saved flare_data.csv with shape:", df.shape)
print(df.head())
