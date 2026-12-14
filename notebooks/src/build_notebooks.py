"""Percent-format sources -> .ipynb (nbformat 4.4), with every figures/*.png embedded as a cell attachment."""
import base64, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

def cells_of(text):
    cells, kind, buf = [], None, []
    def flush():
        if kind is None: return
        lines = buf[:]
        while lines and not lines[-1].strip(): lines.pop()
        while lines and not lines[0].strip(): lines.pop(0)
        if kind == 'markdown': lines = [l[2:] if l.startswith('# ') else ('' if l.strip() == '#' else l) for l in lines]
        if lines: cells.append((kind, lines))
    for line in text.splitlines():
        if line.startswith('# %%'):
            flush(); kind = 'markdown' if '[markdown]' in line else 'code'; buf = []
        else: buf.append(line)
    flush(); return cells

def to_nb(cells):
    out = []
    for kind, lines in cells:
        src = [l + '\n' for l in lines]; src[-1] = src[-1].rstrip('\n')
        if kind == 'markdown':
            cell = dict(cell_type='markdown', metadata={}, source=src); att = {}
            for k, l in enumerate(src):
                for alt, path in re.findall(r'!\[([^\]]*)\]\((figures/[^)]+\.png)\)', l):
                    name = os.path.basename(path)
                    with open(os.path.join(ROOT, path), 'rb') as f: att[name] = {'image/png': base64.b64encode(f.read()).decode()}
                    src[k] = src[k].replace(f']({path})', f'](attachment:{name})')
            if att: cell['attachments'] = att
        else:
            cell = dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src)
        out.append(cell)
    return dict(nbformat=4, nbformat_minor=4, cells=out,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                              language_info=dict(name='python')))

NAMES = ('01_pick_game', '02_grid', '03_generative_language', '04_seeded_english')
for name in (sys.argv[1:] or NAMES):              # e.g. python build_notebooks.py 03_generative_language (rebuilding wipes outputs)
    nb = to_nb(cells_of(open(os.path.join(HERE, name + '.py'), encoding='utf-8').read()))
    with open(os.path.join(ROOT, name + '.ipynb'), 'w', encoding='utf-8') as f: json.dump(nb, f, indent=1, ensure_ascii=False)
    n_md = sum(c['cell_type'] == 'markdown' for c in nb['cells']); n_att = sum(len(c.get('attachments', {})) for c in nb['cells'])
    print(f'{name}.ipynb: {len(nb["cells"])} cells ({n_md} text, {len(nb["cells"]) - n_md} code), {n_att} diagrams embedded')
