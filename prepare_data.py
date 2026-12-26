"""Turn the hospital QA CSV into data/eval/queries.jsonl (also repairs its scrambled blocks)."""
import csv, io, re, sys
from pipelines.techniques.common.io import DATA, nfc, write_jsonl

def repair(s):
    """The header is split ('ID,q' ... 'uestion,answer') and one answer is cut in two."""
    if not s.startswith("ID,q") or s.startswith("ID,question,answer"):
        return s
    moved = s.find("3_Câu hỏi số 9,")
    tail = s.find("uestion,answer\r\n")
    rest = s.find("phải loại trừ các bệnh", tail)
    if min(moved, tail, rest) < 0:
        raise SystemExit("CSV damaged in an unexpected way; check the source file.")
    before, partial = s[4:moved], s[moved:tail]
    middle = s[tail + len("uestion,answer\r\n"):rest]
    return "ID,question,answer\r\n" + partial + s[rest:].rstrip("\r\n") + "\r\n" + middle + before

def main(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        s = repair(f.read())
    rows, seen, out = list(csv.DictReader(io.StringIO(s, newline=""))), set(), []
    for r in rows:
        if None in r or not r["answer"] or not re.match(r"\d+_Câu hỏi số \d+", r["ID"]):
            raise SystemExit(f"Bad record: {r['ID'][:60]!r}")
        q = nfc(re.sub(r"^\s*Câu hỏi số \d+\s*:\s*", "", r["question"])).strip()
        if q.lower() not in seen:
            seen.add(q.lower())
            out.append({"id": r["ID"].strip(), "query": q, "reference_answer": nfc(r["answer"])})
    write_jsonl(DATA / "eval" / "queries.jsonl", out)
    print(f"{len(rows)} records, {len(out)} unique questions")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA / "raw/qa/data1_phusantrunguong_qa.csv")
