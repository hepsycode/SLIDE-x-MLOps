"""Fix notebook to handle empty listrange case."""
import json
import sys
from pathlib import Path


def fix_notebook(notebook_path: Path):
    """Add handling for empty listrange/listrangeI."""
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)

    # Find cell 7 (%%log_time 3) - the one that creates dfS
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 3' in source and 'dfS.columns' in source:
            print(f"Found target cell at index {i}")

            # Replace the cell content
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

            # Jupyter notebooks need each line to end with \n (except the last one)
            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            print("✓ Updated cell to handle empty listrange")
            break

    # Find cell for dfSI (%%log_time 4) and apply same fix
    for i, cell in enumerate(notebook['cells']):
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if '%%log_time 4' in source and 'dfSI.columns' in source:
            print(f"Found target cell for dfSI at index {i}")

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

            # Jupyter notebooks need each line to end with \n (except the last one)
            lines = new_source.split('\n')
            cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
            print("✓ Updated cell to handle empty listrangeI")
            break

    # Save modified notebook
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)

    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fix_notebook_empty_listrange.py <notebook_path>")
        sys.exit(1)

    notebook_path = Path(sys.argv[1])

    if not notebook_path.exists():
        print(f"Error: Notebook not found: {notebook_path}")
        sys.exit(1)

    success = fix_notebook(notebook_path)
    sys.exit(0 if success else 1)
