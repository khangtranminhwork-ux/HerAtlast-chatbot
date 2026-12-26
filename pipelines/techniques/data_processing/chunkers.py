"""Chunkers. Each chunk keeps (doc, start, end) so labels survive any chunking."""
import re
from ..common.io import corpus_files, nfc

def _docs():
    for p in corpus_files():
        yield nfc(p.stem).replace("_", " "), nfc(p.read_text(encoding="utf-8-sig"))

def _chunk(doc, text, start, end, prefix=""):
    return {"id": f"{doc}:{start}-{end}", "doc": doc, "start": start, "end": end,
            "text": prefix + text[start:end].strip()}

def fixed(size=800, overlap=150):
    """Sliding window over words; size and overlap are in characters (approximate)."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    out = []
    for doc, text in _docs():
        words = [m.span() for m in re.finditer(r"\S+", text)]
        i = 0
        while i < len(words):
            j = i
            while j + 1 < len(words) and words[j + 1][1] - words[i][0] <= size:
                j += 1
            out.append(_chunk(doc, text, words[i][0], words[j][1]))
            if j == len(words) - 1:
                break
            k = j + 1
            while k - 1 > i and words[j][1] - words[k - 1][0] <= overlap:
                k -= 1
            i = k
    return out

def section(max_size=2000, add_title=True):
    """Split on the '=======' separators; long sections are split at line ends."""
    out = []
    for doc, text in _docs():
        prefix = f"{doc}. " if add_title else ""
        pos = 0
        for block in re.split(r"(\n=+[ \t]*(?=\n|$))", text):
            start, pos = pos, pos + len(block)
            if not block.strip() or re.fullmatch(r"\n=+[ \t]*", block):
                continue
            a = b = start
            for line in block.splitlines(True):
                if b > a and b + len(line) - a > max_size:
                    out.append(_chunk(doc, text, a, b, prefix))
                    a = b
                b += len(line)
            if text[a:b].strip():
                out.append(_chunk(doc, text, a, b, prefix))
    return out
