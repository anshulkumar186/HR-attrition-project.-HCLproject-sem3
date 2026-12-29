"""Fill the original question notebook with the solutions, run it, and save it."""
import re, sys, time, nbformat
from pathlib import Path
from nbclient import NotebookClient
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sol = {}
for f in sorted(HERE.glob('solutions_part*.py')):
    for block in re.split(r'(?m)^#%% ', f.read_text(encoding='utf-8'))[1:]:
        head, code = block.split('\n', 1); sol[head.strip()] = code.rstrip()
nb = nbformat.read(ROOT.parent / 'hr_ML_Project_QUESTIONS.ipynb', as_version=4); cells, q, used = [], None, set()
for c in nb.cells:
    if c.cell_type == 'markdown':
        m = re.search(r'\*\*Q(\d+)\.\*\*', c.source); q = f'Q{m.group(1)}' if m else q
        src = re.sub(r'(?s)\n---\n\s*> This notebook contains \*\*questions and hints only\*\*.*', '', c.source)
        cells.append(nbformat.v4.new_markdown_cell(src))
    elif q and q not in used:
        cells.append(nbformat.v4.new_code_cell(f'# {q}\n' + sol[q])); used.add(q)
for k, code in sol.items():
    if k.startswith('EXTRA'):
        cells += [nbformat.v4.new_markdown_cell(k.split('|', 1)[1].strip().replace('\\n', '\n')), nbformat.v4.new_code_cell(code)]
missing = [f'Q{i}' for i in range(1, 103) if f'Q{i}' not in used]; assert not missing, missing
nb.cells = cells; nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
t = time.time()
try: NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
finally: nbformat.write(nb, ROOT / 'hr_attrition_project.ipynb')
print(f'{len(used)} questions answered, {len(cells)} cells, {time.time()-t:.0f}s')
