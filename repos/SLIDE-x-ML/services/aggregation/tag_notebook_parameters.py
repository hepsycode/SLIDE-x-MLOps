"""Tag notebook cells with 'parameters' for papermill injection."""
import json
import sys
from pathlib import Path


def tag_parameters_cell(notebook_path: Path, cell_index: int = 1):
    """Add 'parameters' tag to specified cell.

    Args:
        notebook_path: Path to notebook file
        cell_index: Index of cell to tag (default: 1, which is cell 2)
    """
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)

    # Get target cell
    if cell_index >= len(notebook['cells']):
        print(f"Error: Cell index {cell_index} out of range (notebook has {len(notebook['cells'])} cells)")
        return False

    cell = notebook['cells'][cell_index]

    # Add parameters tag
    if 'metadata' not in cell:
        cell['metadata'] = {}
    if 'tags' not in cell['metadata']:
        cell['metadata']['tags'] = []

    if 'parameters' not in cell['metadata']['tags']:
        cell['metadata']['tags'].append('parameters')
        print(f"✓ Added 'parameters' tag to cell {cell_index}")
    else:
        print(f"Cell {cell_index} already has 'parameters' tag")

    # Save modified notebook
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)

    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tag_notebook_parameters.py <notebook_path> [cell_index]")
        sys.exit(1)

    notebook_path = Path(sys.argv[1])
    cell_index = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    if not notebook_path.exists():
        print(f"Error: Notebook not found: {notebook_path}")
        sys.exit(1)

    success = tag_parameters_cell(notebook_path, cell_index)
    sys.exit(0 if success else 1)
