import re
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

df = load_dataset("Sukuna404/egyptian_laws_dataset", split="train").to_pandas()
chunks = re.split(r"\n(?=\s*(?:ال)?مادة\s*\(?\s*\d+)", df.loc[9, "text"])
chunks = [c.strip() for c in chunks if c.strip()]

model = SentenceTransformer("intfloat/multilingual-e5-small")
vectors = model.encode(["passage: " + c for c in chunks], normalize_embeddings=True)

tests = [
    ("ما هي مدة الإجازة السنوية؟", 124),
    ("ما هي مدة فترة الاختبار؟", 90),
    ("كم مدة إجازة الوضع؟", 54),
]

hit1 = hit3 = 0
for question, article in tests:
    q = model.encode("query: " + question, normalize_embeddings=True)
    top = [int(i) + 1 for i in (vectors @ q).argsort()[::-1][:3]]
    hit1 += article == top[0]
    hit3 += article in top
    print(article, top)

print(f"Hit@1: {hit1}/{len(tests)}  Hit@3: {hit3}/{len(tests)}")