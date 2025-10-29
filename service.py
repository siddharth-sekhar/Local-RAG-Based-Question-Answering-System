from typing import List, Dict
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from .vector import retriever


MODEL_NAME = "llama3.2"


_prompt_template = """
You are an expert in answering questions about pizza restaurants.
Answer in at most 3 sentences. Do not add follow-up questions.

Here are relevant reviews:
{reviews}

Question: {question}
"""


_prompt = ChatPromptTemplate.from_template(_prompt_template)
_model = OllamaLLM(model=MODEL_NAME)
_chain = _prompt | _model


def _format_reviews(docs: List) -> str:
    formatted: List[str] = []
    for d in docs:
        rating = d.metadata.get("rating", "?")
        date = d.metadata.get("date", "?")
        upvotes = d.metadata.get("upvotes", "0")
        # Include the id if present in content (first token) for traceability
        formatted.append(f"[rating={rating} | date={date} | upvotes={upvotes}] {d.page_content}")
    return "\n".join(formatted)


def retrieve_reviews(question: str, k: int = 5) -> List:
    # For LangChain >= 0.1 retrievers are Runnables; use invoke()
    docs = retriever.invoke(question)
    return docs[:k] if k else docs


def answer_question(question: str) -> Dict[str, object]:
    docs = retrieve_reviews(question, k=5)
    reviews_text = _format_reviews(docs)
    answer = _chain.invoke({"reviews": reviews_text, "question": question})
    return {
        "answer": answer,
        "documents": docs,
    }


