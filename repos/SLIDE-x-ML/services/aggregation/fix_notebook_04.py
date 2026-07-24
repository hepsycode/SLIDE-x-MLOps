"""Fix notebook 04 to handle missing area files for SW ISAs."""
import json
import sys
from pathlib import Path


def fix_notebook_04(notebook_path: Path):
    """Add handling for empty pathFileA (SW ISAs don't have area files)."""
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)

    fixes_applied = 0

    # Find cell with %%log_time 7 that processes area files
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 7' in source and 'pathFileA' in source and 'dfATot' in source:
            print(f"Fixing cell {i} (area file processing)")

            # Wrap the entire cell logic in a check for non-empty pathFileA
            new_source = """%%log_time 7

# area parameters file - only for HW ISAs
if len(pathFileA) == 0:
    print("No area files found (expected for SW ISAs). Skipping area processing.")
    dfATot = pd.DataFrame()
else:
    for i in range(0, len(pathFileA)):
        path = pathFileA[i]
        dfATemp = pd.read_csv(path, sep=',',engine='python')

        if os.name == 'nt':
            spR = rootFileA[i].split('\\\\')
        else:
            spR = rootFileA[i].split('/')
        matrixVectorSize = spR[-1]
        optFlag = spR[-2]
        datatype = spR[-3]
        device = spR[-4]
        board = 'xc7a100t-1csg324-Artix-7-200-MHz'  # spR[-4]
        function = spR[-5]
        dfATemp['DEVICE'] = device
        dfATemp['BOARD'] = board
        dfATemp['FUNCTION'] = function
        dfATemp['DATA_TYPE'] = datatype
        dfATemp['OPT_FLAG'] = optFlag
        dfATemp['MV_SIZE'] = matrixVectorSize
        dfATemp['inputName'] = dfATemp['ID_VAL'].map(lambda x: x.lstrip('values_') if isinstance(x, str) else x)
        dfATemp['inputName'] = dfATemp['inputName'].astype(int)
        dfATemp.sort_values('inputName')

        if i == 0:
            dfATot = dfATemp
        else:
            frames = [dfATot, dfATemp]
            dfATot = pd.concat(frames)

    b = dfATot['Clock_Cycles']/dfATot['Max_Freq']
    b = b.values.tolist()
    dfATot['Time'] = b

    c = (30/dfATot['Max_Freq'])*dfATot['Clock_Cycles']
    c = c.values.tolist()
    dfATot['Energy'] = c
    dfATot = dfATot.drop('ID_VAL', axis=1)
"""

            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            fixes_applied += 1
            break

    # Also fix the merge cell (%%log_time 9)
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 9' in source and 'common_columns' in source and 'dfATot' in source:
            print(f"Fixing cell {i} (DataFrame merge with area data)")

            new_source = """%%log_time 9

# Merge DataFrames - handle SW ISAs (no area data) vs HW ISAs (has area data)
if len(dfATot) == 0:
    # SW ISA: No area data, just merge dfHTot and dfMTot
    print("SW ISA detected: merging without area data")
    common_columns = set(dfHTot.columns).intersection(set(dfMTot.columns))
    common_columns = list(common_columns)
    dfTot = pd.merge(dfHTot, dfMTot, on=common_columns, how='left', sort=False)
else:
    # HW ISA: Merge all three DataFrames including area data
    print("HW ISA detected: merging with area data")
    common_columns = set(dfHTot.columns).intersection(set(dfMTot.columns)).intersection(set(dfATot.columns))
    common_columns = list(common_columns)
    dfTot = pd.merge(dfHTot, dfMTot, on=common_columns, how='left', sort=False)
    dfTot = pd.merge(dfTot, dfATot, on=common_columns, how='left', sort=False)

# Display the resulting DataFrame
# print(dfTot)
"""

            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            fixes_applied += 1
            break

    # Save modified notebook
    if fixes_applied > 0:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(notebook, f, indent=1)
        print(f"✓ Applied {fixes_applied} fixes to {notebook_path.name}")
        return True
    else:
        print("No target cells found")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fix_notebook_04.py <notebook_path>")
        sys.exit(1)

    notebook_path = Path(sys.argv[1])

    if not notebook_path.exists():
        print(f"Error: Notebook not found: {notebook_path}")
        sys.exit(1)

    success = fix_notebook_04(notebook_path)
    sys.exit(0 if success else 1)
