# build a notebook from a cell script and run it: cells start with '# %%' (code) or '# %% [markdown]' (text, every line after '# ')
import os
import sys
import nbformat
from nbclient import NotebookClient

ROOTPATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKPATH = os.path.join(ROOTPATH, 'notebooks')


# split a cell script into a list of (kind, text) cells
def read_cells(path):
    cells = []
    kind = None
    lines = []
    with open(path) as handle:
        for line in handle.read().split('\n'):
            if line.startswith('# %%'):
                if kind is not None:
                    cells.append((kind, lines))
                kind = 'markdown' if '[markdown]' in line else 'code'
                lines = []
            elif kind is not None:
                lines.append(line)
    cells.append((kind, lines))
    return cells


# notebook object from the cells: markdown lines lose their leading comment sign, empty lines at the ends are dropped
def make_notebook(cells):
    notebook = nbformat.v4.new_notebook()
    for kind, lines in cells:
        if kind == 'markdown':
            lines = [line[2:] if line.startswith('# ') else line.lstrip('#') for line in lines]
        text = '\n'.join(lines).strip('\n')
        if text == '':
            continue
        notebook.cells.append(nbformat.v4.new_markdown_cell(text) if kind == 'markdown' else nbformat.v4.new_code_cell(text))
    notebook.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    return notebook


# build one notebook from its cell script, run it in the notebooks folder when asked, and save it
def main():
    name = sys.argv[1]
    run = len(sys.argv) < 3 or sys.argv[2] != 'norun'
    notebook = make_notebook(read_cells(os.path.join(NOTEBOOKPATH, 'src', name + '.py')))
    if run:
        client = NotebookClient(notebook, timeout=None, kernel_name='python3', resources={'metadata': {'path': NOTEBOOKPATH}})
        client.execute()
    nbformat.write(notebook, os.path.join(NOTEBOOKPATH, name + '.ipynb'))
    print('built ' + name + ', cells ' + str(len(notebook.cells)))


if __name__ == '__main__':
    main()
