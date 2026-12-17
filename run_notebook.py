"""Run all notebook cells; --in-process supports socket-restricted hosts."""
from pathlib import Path
import argparse
import os
import nbformat

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--in-process', action='store_true')
args = parser.parse_args()
os.chdir(root)
path = root / 'spam.ipynb'
nb = nbformat.read(path, as_version=4)
if args.in_process:
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    shell = InteractiveShell.instance()
    count = 0
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        count += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        result.raise_error()
        cell.execution_count = count
        cell.outputs = []
        for name, value in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
            if value:
                cell.outputs.append(nbformat.v4.new_output('stream', name=name, text=value))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
        print(f'Cell {count} complete')
else:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata':{'path':str(root)}}).execute()
nbformat.write(nb, path)
print('Executed notebook and saved model, vectorizer and reports.')
