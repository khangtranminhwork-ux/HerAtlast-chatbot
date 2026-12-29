"""Structure-aware chunking: stays inside a section and tells each chunk where it came from."""
import re
from .chunkers import _docs

def _units(text, start, end, max_size):
    """(start, end) of lines; lines longer than max_size are cut at sentence ends."""
    for line in re.finditer(r"[^\n]+", text[start:end]):
        a, b = start + line.start(), start + line.end()
        if b - a <= max_size:
            if text[a:b].strip():
                yield a, b
            continue
        for s in re.finditer(r".+?(?:[.!?;](?=\s)|$)", text[a:b]):
            if s.group().strip():
                yield a + s.start(), a + s.end()

def structured(max_size=800, overlap_units=1, heading=True):
    out = []
    for doc, text in _docs():
        pos = 0
        for block in re.split(r"(\n=+[ \t]*(?=\n|$))", text):
            start, pos = pos, pos + len(block)
            if not block.strip() or re.fullmatch(r"\n=+[ \t]*", block):
                continue
            # e.g. "Triệu chứng, dấu hiệu khi mắc bệnh X: ..." -> that heading
            found = re.match(r"\s*([^\n:.]{10,120}):", block)
            prefix = doc + ". " + (found[1].strip() + ". " if heading and found else "")
            units = list(_units(text, start, pos, max_size))
            i = 0
            while i < len(units):
                j = i
                while j + 1 < len(units) and units[j + 1][1] - units[i][0] <= max_size:
                    j += 1
                a, b = units[i][0], units[j][1]
                body = text[a:b].strip()
                # the first chunk of a section already begins with its heading
                lead = doc + ". " if heading and found and body.startswith(found[1]) else prefix
                out.append({"id": f"{doc}:{a}-{b}", "doc": doc, "start": a, "end": b,
                            "text": lead + body})
                if j == len(units) - 1:
                    break
                i = max(i + 1, j + 1 - overlap_units)
    return out
