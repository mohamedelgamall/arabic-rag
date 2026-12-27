# Arabic RAG: Egyptian Labor Law Assistant

Ask a question in Arabic about Egyptian Labor Law No. 14 of 2025. The app retrieves the 3 closest articles and a local LLM answers from them.

## How it works

- **Data:** [Sukuna404/egyptian_laws_dataset](https://huggingface.co/datasets/Sukuna404/egyptian_laws_dataset), 298 articles
- **Chunking:** one chunk per article
- **Embeddings:** `intfloat/multilingual-e5-small`
- **LLM:** `qwen2.5:3b` via Ollama (local, CPU)
- **UI:** Gradio, showing the answer and the retrieved articles

## Run

Install [Ollama](https://ollama.com), then:

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
python app.py      # web UI
python embed.py    # terminal version
```

## Evaluation

`python eval.py` checks whether the correct article is retrieved for the questions in `questions.csv`.

| Embedding model | Hit@1 | Hit@3 |
|---|---|---|
| multilingual-e5-small | 12/20 (60%) | 17/20 (85%) |
| multilingual-e5-base | 11/20 (55%) | 15/20 (75%) |

## Limitations

- The scores measure retrieval only, not the correctness of the generated answer.
- The test set is small (20 questions), and some questions were revised during label review.
- Answers can miss details, so always check the retrieved article text.
- This is a learning project, not legal advice.

## Next

- Improve retrieval for colloquial Egyptian questions
- Evaluate the generated answers
- PDF support
