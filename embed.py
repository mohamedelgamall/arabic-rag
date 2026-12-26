import ollama
from sentence_transformers import SentenceTransformer
chunks =[
    "مادة 1: الموظف له إجازة سنوية 21 يوم.",
    "مادة 2: فترة الإختبار لا تزيد عن 3 شهور.",
    "مادة 3: مواعيد العمل 8 ساعات في اليوم.",
]
model =SentenceTransformer("intfloat/multilingual-e5-small")
doc_vectors = model.encode(
    ["passage: " + c for c in chunks], normalize_embeddings=True
)
question = "أقدر آخد كام يوم راحة في السنة؟"
q_vector = model.encode("query: "+ question, normalize_embeddings=True)

scores = doc_vectors @ q_vector

for chunk, score in zip(chunks, scores):
    print(round(float(score), 3), chunk)
    
print("Best:", chunks[scores.argmax()])

while True:
    question =input("\nQuestion (or q): ")
    if question == "q":
        break
    
    q_vector = model.encode("query: " + question, normalize_embeddings=True)
    scores = doc_vectors @ q_vector
    top = scores.argsort()[::-1][:2]
    context = "\n".join(chunks[i] for i in top)
    
    prompt = f"""Text:
    {context}

    Question: {question}

    Answer the question using the text above. Reply in Arabic with the article number.
    If the text has nothing about the question, reply: مش لاقي"""

    print("\n--- context ---")
    print(context)

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[{"role": "user", "content": prompt}],
        options={"num_gpu": 0, "temperature": 0},
    )
    print("\nAnswer:", response["message"]["content"])