import re
from datasets import load_dataset

df = load_dataset("Sukuna404/egyptian_laws_dataset", split="train").to_pandas()
text = df.loc[9, "text"]

chunks = re.split(r"\n(?=\s*(?:ال)?مادة\s*\(?\s*\d+)", text)
chunks = [c.strip() for c in chunks if c.strip()]

print("Chunks:", len(chunks))
print("--- first ---")
print(chunks[0][:300])
print("--- last ---")
print(chunks[-1][:300])