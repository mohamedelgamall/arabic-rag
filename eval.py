import csv
import re
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer

df = load_dataset("Sukuna404/egyptian_laws_dataset", split="train").to_pandas()
chunks = re.split(r"\n(?=\s*(?:ال)?مادة\s*\(?\s*\d+)", df.loc[9, "text"])
chunks = [c.strip() for c in chunks if c.strip()]


# رقم المادة من عنوانها نفسه، مش من ترتيب الـ chunk
def article_number(chunk):
    m = re.match(r"(?:ال)?مادة\s*\(?\s*(\d+)", chunk)
    return int(m.group(1)) if m else None


numbers = [article_number(c) for c in chunks]
shifted = sum(n is not None and n != i + 1 for i, n in enumerate(numbers))
print(f"chunks: {len(chunks)} | ترتيبها مختلف عن رقم المادة: {shifted}")

model = SentenceTransformer("intfloat/multilingual-e5-small")
vectors = model.encode(["passage: " + c for c in chunks], normalize_embeddings=True)

path = Path(__file__).with_name("questions.csv")
with path.open(encoding="utf-8-sig", newline="") as f:
    tests = [(r["question"], int(r["article"])) for r in csv.DictReader(f)]

hit1 = hit3 = 0
misses = []
for question, article in tests:
    q = model.encode("query: " + question, normalize_embeddings=True)
    top = [numbers[i] for i in (vectors @ q).argsort()[::-1][:3]]
    hit1 += article == top[0]
    hit3 += article in top
    if article != top[0]:
        misses.append((question, article, top))

print("\nالأسئلة اللي المادة الصح فيها مش أول نتيجة:")
for question, article, top in misses:
    print(f"- {question} | الصح: {article} | النتايج: {top}")

n = len(tests)
print(f"\nHit@1: {hit1}/{n} ({hit1/n:.0%})  Hit@3: {hit3}/{n} ({hit3/n:.0%})")
