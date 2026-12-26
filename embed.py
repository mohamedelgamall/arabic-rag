import re
import ollama
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

df = load_dataset("Sukuna404/egyptian_laws_dataset", split="train").to_pandas()
text = df.loc[9, "text"]
chunks = re.split(r"\n(?=\s*(?:ال)?مادة\s*\(?\s*\d+)", text)
chunks = [c.strip() for c in chunks if c.strip()]

model = SentenceTransformer("intfloat/multilingual-e5-small")
doc_vectors = model.encode(["passage: " + c for c in chunks], normalize_embeddings=True)

while True:
    question = input("\nQuestion (or q): ")
    if question == "q":
        break

    q_vector = model.encode("query: " + question, normalize_embeddings=True)
    top = (doc_vectors @ q_vector).argsort()[::-1][:3]
    context = "\n\n".join(chunks[i] for i in top)
    print("Retrieved articles:", [int(i) + 1 for i in top])

    prompt = f"""Text:
{context}

Question: {question}

Answer the question using the text above. Reply in Arabic with the article number.
If the text has nothing about the question, reply: مش لاقي"""

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[{"role": "user", "content": prompt}],
        options={"num_gpu": 0, "temperature": 0, "num_ctx": 8192},
    )
    print("\nAnswer:", response["message"]["content"])