import re

import gradio as gr
import ollama
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

df = load_dataset("Sukuna404/egyptian_laws_dataset", split="train").to_pandas()
text = df.loc[9, "text"]
chunks = re.split(r"\n(?=\s*(?:ال)?مادة\s*\(?\s*\d+)", text)
chunks = [c.strip() for c in chunks if c.strip()]

model = SentenceTransformer("intfloat/multilingual-e5-small")
doc_vectors = model.encode(["passage: " + c for c in chunks], normalize_embeddings=True)


def ask(question):
    if not question.strip():
        return "اكتب سؤال الأول", ""

    q_vector = model.encode("query: " + question, normalize_embeddings=True)
    top = (doc_vectors @ q_vector).argsort()[::-1][:3]
    context = "\n\n".join(chunks[i] for i in top[:1])
    all_sources = "\n\n".join(chunks[i] for i in top)

    prompt = f"""النص:
{context}

السؤال: {question}

جاوب من النص اللي فوق بس. اذكر رقم المادة وكل حالة وعدد أيامها مرة واحدة، واكتب الأعداد بالحروف زي ما هي في النص. متعملش ملخص، ومتجمعش أرقام."""

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[{"role": "user", "content": prompt}],
        options={"num_gpu": 0, "temperature": 0, "num_ctx": 8192},
    )
    answer = re.sub(r"\s*\([IVXLCDM]+\)", "", response["message"]["content"])
    return answer, all_sources


with gr.Blocks(title="مساعد قانون العمل المصري") as demo:
    gr.Markdown("# مساعد قانون العمل المصري\nللتجربة فقط، راجع نص المادة قبل ما تعتمد على الإجابة.")
    question = gr.Textbox(label="سؤالك", rtl=True)
    button = gr.Button("اسأل", variant="primary")
    answer = gr.Textbox(label="الإجابة", lines=5, rtl=True)
    sources = gr.Textbox(label="المواد اللي الإجابة مبنية عليها", lines=12, rtl=True)

    button.click(ask, inputs=question, outputs=[answer, sources])
    question.submit(ask, inputs=question, outputs=[answer, sources])

if __name__ == "__main__":
    demo.launch()

