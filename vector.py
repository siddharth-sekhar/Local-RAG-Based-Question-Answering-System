from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
CSV_PATH = SCRIPT_DIR / "pizza-hut-reviews.csv"

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Required file not found: {CSV_PATH}\n"
        f"Make sure 'pizza-hut-reviews.csv' is in the backend directory."
    )

df = pd.read_csv(CSV_PATH)


embeddings = OllamaEmbeddings(model="mxbai-embed-large")
db_location = str(SCRIPT_DIR / "chroma_langchain_db")
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    for _, row in df.iterrows():
        document = Document(
            page_content=f"{row['id']} {row['review']}",
            metadata={
                "rating": row["ratings"],
                "date": row["created_at"],
                "upvotes": row["upvotes"]
            }
        )
        ids.append(str(row["id"]))
        documents.append(document)

    vector_store = Chroma(
        collection_name="restaurant_reviews",
        persist_directory=db_location,
        embedding_function=embeddings
    )

    vector_store.add_documents(documents=documents, ids=ids)

    
    print(f"✅ Added {len(documents)} documents (embeddings) to Chroma DB.")

else:
    vector_store = Chroma(
        collection_name="restaurant_reviews",
        persist_directory=db_location,
        embedding_function=embeddings
    )

    
    print(f"📁 Existing Chroma DB loaded with {len(vector_store.get()['ids'])} documents.")


retriever = vector_store.as_retriever(search_kwargs={"k": 10})
