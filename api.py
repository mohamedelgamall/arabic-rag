from fastapi import FastAPI
from pydantic import BaseModel
from app import ask

app =FastAPI()

class Question(BaseModel):
    question: str 

@app.get("/")
def home():
    return {"status": "ok"}

@app.post("/ask")
def ask_question(body:Question):
    answer, sources = ask(body.question)
    return {"answer": answer, "source": sources}
