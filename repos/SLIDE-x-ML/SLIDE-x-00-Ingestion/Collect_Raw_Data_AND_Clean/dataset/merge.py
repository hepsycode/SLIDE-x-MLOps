import pandas as pd

# Paths to the original CSV files
file1 = 'Atmega328p-KERNEL-DECIMAL.csv'
file2 = 'Atmega328p-KERNEL-INT.csv'
file3 = 'Atmega328p-RECIPE-DECIMAL.csv'
file4 = 'Atmega328p-RECIPE-INT.csv'

# Read the CSV files into DataFrames
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)
df3 = pd.read_csv(file3)
df4 = pd.read_csv(file4)

# Concatenate all DataFrames into one
merged_df = pd.concat([df1, df2, df3, df4], ignore_index=True)

# Optional: remove duplicate rows if needed
# merged_df.drop_duplicates(inplace=True)

# Write the merged DataFrame to a new CSV file
merged_df.to_csv('Atmega328p.csv', index=False)

print("Merge completed! File saved as 'ARMv4T.csv'.")