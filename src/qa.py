import os
import google.generativeai as genai
from dotenv import load_dotenv
from src.vectorstore import search

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.5-flash-lite"  # update if "model not found"
llm = genai.GenerativeModel(MODEL_NAME)


def answer_question(question):
    hits = search(question, k=5)
    if not hits:
        return "Your knowledge base is empty. Add a PDF, text, audio or video first.", []
    context = "\n\n".join(
        f"[{h['source']} | {h['location']}]\n{h['text']}" for h in hits
    )
    prompt = f"""Answer the question using ONLY the context below.
Cite sources like (file, location), where location is a page number or a timestamp.
If the answer is not in the context, say "I don't know based on the documents."

Context:
{context}

Question: {question}"""
    response = llm.generate_content(prompt)
    return response.text, hits