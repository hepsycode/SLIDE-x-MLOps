"""Complete fix for notebook to handle empty dataframes."""
import json
import sys
from pathlib import Path


def fix_notebook(notebook_path: Path):
    """Add handling for empty listrange/listrangeI throughout notebook."""
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)

    modifications_made = 0

    # Fix cell for dfS creation (%%log_time 3)
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 3' in source and 'dfS.columns' in source:
            print(f"Fixing cell {i} (dfS creation)")
            new_source = """%%log_time 3

# Handle case where listrange might not have data (only indexed parameters exist)
listrangeS = pd.DataFrame(listrange)
listdtS = pd.Series(listdt)
listfunS = pd.Series(listfun)
listdevS = pd.Series(listdev)

# Check if listrangeS has proper 2-column structure
if listrangeS.shape[1] == 1:
    # No scalar parameters found - create empty DataFrame
    print(f"Warning: No scalar parameters found (only indexed). Creating empty dfS.")
    dfS = pd.DataFrame(columns=['DEVICE', 'FUNCTION', 'DATA_TYPE', 'DATA_START', 'DATA_RANGE'])
else:
    # Normal case: scalar parameters exist
    dfS = pd.concat([listdevS, listfunS, listdtS, listrangeS], axis=1)
    dfS.columns = ['DEVICE', 'FUNCTION', 'DATA_TYPE', 'DATA_START', 'DATA_RANGE']
    dfS = dfS.iloc[1:]
"""
            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            modifications_made += 1
            break

    # Fix cell for dfSI creation (%%log_time 4)
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 4' in source and 'dfSI.columns' in source:
            print(f"Fixing cell {i} (dfSI creation)")
            new_source = """%%log_time 4

# Handle case where listrangeI might not have data
listrangeIS = pd.DataFrame(listrangeI)
listdtIS = pd.Series(listdtI)
listfunIS = pd.Series(listfunI)
listdevIS = pd.Series(listdevI)

# Check if listrangeIS has proper 2-column structure
if listrangeIS.shape[1] == 1:
    # No indexed parameters found - create empty DataFrame
    print(f"Warning: No indexed parameters found. Creating empty dfSI.")
    dfSI = pd.DataFrame(columns=['DEVICE', 'FUNCTION', 'DATA_TYPE', 'DATA_START', 'DATA_RANGE'])
else:
    # Normal case: indexed parameters exist
    dfSI = pd.concat([listdevIS, listfunIS, listdtIS, listrangeIS], axis=1)
    dfSI.columns = ['DEVICE', 'FUNCTION', 'DATA_TYPE', 'DATA_START', 'DATA_RANGE']
    dfSI = dfSI.iloc[1:]
"""
            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            modifications_made += 1
            break

    # Fix cell for RANGE_S computation (%%log_time 5)
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 5' in source and "dfS.groupby" in source:
            print(f"Fixing cell {i} (RANGE_S computation)")
            new_source = """%%log_time 5

# Skip if dfS is empty
if len(dfS) == 0:
    dfS['RANGE_S'] = []
    print("Skipping RANGE_S computation for empty dfS")
else:
    serS = dfS.groupby(['DATA_TYPE'])['DATA_RANGE'].max()

    n = 3
    ws = 10
    arrlM = []
    for d in range(0, len(serS)):
        arrlimt = []
        ml = 0
        w = (serS.iloc[d] - ml) // n
        for h in range(n):
            arrlimt.append(ml + h*w)
        arrlM.append(arrlimt)

    for index, row in dfS.iterrows():
        clf = 0
        for p in range(0, len(serS)):
            if row['DATA_TYPE'] == serS.index[p]:
                ind = p
                arrl = arrlM[ind]
                for u in range(0, len(arrl)-1):
                    if (row['DATA_RANGE'] > arrl[u]) and (row['DATA_RANGE'] <= arrl[u+1]):
                        clf = u + 1
                    elif (row['DATA_RANGE'] > arrl[u+1]):
                        clf = len(arrl)
        dfS.at[index, 'RANGE_S'] = clf
"""
            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            modifications_made += 1
            break

    # Fix cell for RANGE_SI computation (%%log_time 6)
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 6' in source and "dfSI.groupby" in source:
            print(f"Fixing cell {i} (RANGE_SI computation)")
            new_source = """%%log_time 6

# Skip if dfSI is empty
if len(dfSI) == 0:
    dfSI['RANGE_SI'] = []
    print("Skipping RANGE_SI computation for empty dfSI")
else:
    serSI = dfSI.groupby(['DATA_TYPE'])['DATA_RANGE'].max()

    n = 3
    ws = 10
    arrlM = []
    for d in range(0, len(serSI)):
        arrlimt = []
        ml = 0
        w = (serSI.iloc[d] - ml) // n
        for h in range(n):
            arrlimt.append(ml + h*w)
        arrlM.append(arrlimt)

    for index, row in dfSI.iterrows():
        clf = 0
        for p in range(0, len(serSI)):
            if row['DATA_TYPE'] == serSI.index[p]:
                ind = p
                arrl = arrlM[ind]
                for u in range(0, len(arrl)-1):
                    if (row['DATA_RANGE'] > arrl[u]) and (row['DATA_RANGE'] <= arrl[u+1]):
                        clf = u + 1
                    elif (row['DATA_RANGE'] > arrl[u+1]):
                        clf = len(arrl)
        dfSI.at[index, 'RANGE_SI'] = clf
"""
            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            modifications_made += 1
            break

    # Save modified notebook
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)

    print(f"\n✓ Applied {modifications_made} fixes to {notebook_path.name}")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fix_notebook_complete.py <notebook_path>")
        sys.exit(1)

    notebook_path = Path(sys.argv[1])

    if not notebook_path.exists():
        print(f"Error: Notebook not found: {notebook_path}")
        sys.exit(1)

    success = fix_notebook(notebook_path)
    sys.exit(0 if success else 1)
