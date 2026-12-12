# copy the text cells of a cell script into its executed notebook without running it again: used when only the reading notes changed; stops if any code cell differs
import os
import sys
import nbformat
import build_notebook as builder

ROOTPATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKPATH = os.path.join(ROOTPATH, 'notebooks')


# replace the markdown cells of the executed notebook by those of the cell script, cell by cell
def main():
    name = sys.argv[1]
    fresh = builder.make_notebook(builder.read_cells(os.path.join(NOTEBOOKPATH, 'src', name + '.py')))
    path = os.path.join(NOTEBOOKPATH, name + '.ipynb')
    executed = nbformat.read(path, as_version=4)
    if len(fresh.cells) != len(executed.cells):
        raise ValueError('the number of cells differs: run the notebook again')
    changed = 0
    for new, old in zip(fresh.cells, executed.cells):
        if new.cell_type != old.cell_type:
            raise ValueError('the order of cells differs: run the notebook again')
        if new.cell_type == 'code' and new.source != old.source:
            raise ValueError('a code cell differs: run the notebook again')
        if new.cell_type == 'markdown' and new.source != old.source:
            old.source = new.source
            changed = changed + 1
    nbformat.write(executed, path)
    print('text cells updated in ' + name + ': ' + str(changed))


if __name__ == '__main__':
    main()
