"""Return only completed training records, without any image IDs or raw labels."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent/'scores'
print(json.dumps({kind: [json.loads(f.read_text()) for f in sorted((root/kind).glob('*.json'))]
                  for kind in ('mlp', 'supervised', 'itai')}, allow_nan=False))
