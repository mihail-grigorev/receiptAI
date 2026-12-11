"""Update runnable Kaggle cells from the CLI source, leaving executed snapshots intact."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / 'research/methods/neural'
source = (folder / 'train_neural_v2.py').read_text(encoding='utf-8').rsplit('\ndef main():', 1)[0].rstrip()
markers = ['def load_baskets(', 'def write_json(', '@dataclass\nclass Catalog:',
           'class PartialBackbone(', 'class EASE:', 'def plot_results(', 'def run_pipeline(']
starts = [0] + [source.index(m) for m in markers]
notebook_path = folder / 'kaggle_receipt_ai_hf_v2.ipynb'
nb = json.loads(notebook_path.read_text(encoding='utf-8'))
for index, start, end in zip((4, 6, 8, 10, 12, 14, 16, 18), starts, starts[1:] + [len(source)]):
    nb['cells'][index]['source'] = (source[start:end].strip() + '\n').splitlines(keepends=True)
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
note = ('Текущая версия исправляет порядок set-семплирования и нулевой UNKNOWN. '
        'Исторические метрики относятся к неизменённым snapshots в experiments/.')
intro = ''.join(nb['cells'][0]['source']).rstrip()
if note not in intro:
    intro += '\n\n' + note
nb['cells'][0]['source'] = (intro + '\n').splitlines(keepends=True)
notebook_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(notebook_path)
