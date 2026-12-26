import hashlib, json, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA, ARTIFACTS, RESULTS, FIGURES = (ROOT / n for n in ("data", "artifacts", "results", "figures"))

def nfc(text):
    """Vietnamese text can be encoded two ways; normalise so they match."""
    return unicodedata.normalize("NFC", text)

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

def read_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True).encode())
    return h.hexdigest()[:10]

def corpus_files():
    return sorted((DATA / "raw" / "corpus").rglob("*.txt"))

def corpus_fingerprint():
    return digest(*[x for p in corpus_files() for x in (nfc(p.stem), p.read_bytes())])
