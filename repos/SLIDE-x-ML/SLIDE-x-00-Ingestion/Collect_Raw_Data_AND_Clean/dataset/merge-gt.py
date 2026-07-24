import pandas as pd

# Paths to the original CSV files
# file1 = 'Atmega328p-KERNEL-DECIMAL.csv'
# file2 = 'Atmega328p-KERNEL-INT.csv'
# file3 = 'Atmega328p-RECIPE-DECIMAL.csv'
# file4 = 'Atmega328p-RECIPE-INT.csv'

# file1 = 'Arm-KERNEL-DECIMAL.csv'
# file2 = 'Arm-KERNEL-INT.csv'
# file3 = 'Arm-RECIPE-DECIMAL.csv'
# file4 = 'Arm-RECIPE-INT.csv'

# file1 = 'Leon3-KERNEL-DECIMAL.csv'
# file2 = 'Leon3-KERNEL-INT.csv'
# file3 = 'Leon3-RECIPE-DECIMAL.csv'
# file4 = 'Leon3-RECIPE-INT.csv'

# file1 = 'RiscV-KERNEL-DECIMAL.csv'
# file2 = 'RiscV-KERNEL-INT.csv'
# file3 = 'RiscV-RECIPE-DECIMAL.csv'
# file4 = 'RiscV-RECIPE-INT.csv'

# file1 = 'Thumb-KERNEL-DECIMAL.csv'
# file2 = 'Thumb-KERNEL-INT.csv'
# file3 = 'Thumb-RECIPE-DECIMAL.csv'
# file4 = 'Thumb-RECIPE-INT.csv'

file1 = 'xc7a100t-1csg324-Artix-7-200-MHz-KERNEL-DECIMAL.csv'
file2 = 'xc7a100t-1csg324-Artix-7-200-MHz-KERNEL-INT.csv'
file3 = 'xc7a100t-1csg324-Artix-7-200-MHz-RECIPE-DECIMAL.csv'
file4 = 'xc7a100t-1csg324-Artix-7-200-MHz-RECIPE-INT.csv'

# Read the CSVs
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)
df3 = pd.read_csv(file3)
df4 = pd.read_csv(file4)

# Merge all DataFrames
merged_df = pd.concat([df1, df2, df3, df4], ignore_index=True)

# Define FUNCTION values to extract for ground truth
ground_truth_functions = ["bfs", "cnt", "fac", "insertionsort"]

# Filter rows for ground truth
ground_truth_df = merged_df[merged_df["FUNCTION"].isin(ground_truth_functions)]

# Filter remaining rows for train/test
train_test_df = merged_df[~merged_df["FUNCTION"].isin(ground_truth_functions)]

# Save the outputs
ground_truth_df.to_csv("Artix_7_ground_truth.csv", index=False)
train_test_df.to_csv("Artix_7_train_test.csv", index=False)

# Show unique FUNCTION values in the train/test file
print("Unique FUNCTION values in train/test dataset:")
print(train_test_df["FUNCTION"].unique())