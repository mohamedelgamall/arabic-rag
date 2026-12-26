# Arabic RAG (Work in Progress)
A small RAG demo over sample Arabic text.
- Chunking by article
- Embeddings: multilingual-e5-small
- LLM: qwen2.5:3b via Ollama (local, CPU)

Run:
pip install -r requirements.txt
ollama pull qwen2.5:3b
python embed.py

Next: PDF support and evaluation.