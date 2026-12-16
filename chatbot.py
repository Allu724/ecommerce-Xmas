from pathlib import Path

import pandas as pd
from langchain_ollama import ChatOllama, OllamaEmbeddings
from sklearn.metrics.pairwise import cosine_similarity


catalog_path = Path(__file__).resolve().with_name(
    "Ecommerce_Xmas_Offers_1000_Products.csv"
)
df = pd.read_csv(catalog_path)

documents = df.astype(str).apply(
    lambda row: " | ".join(f"{col}: {row[col]}" for col in df.columns),
    axis=1,
).tolist()

print("Christmas products loaded:", len(documents))

embeddings_model = OllamaEmbeddings(model="nomic-embed-text")
document_embeddings = embeddings_model.embed_documents(documents)
print("Product embeddings created successfully!")

llm = ChatOllama(model="llama3.2", temperature=0)

while True:
    question = input("\nYou: ").strip()

    if question.lower() in {"exit", "quit"}:
        print("Chatbot: Merry Christmas! Goodbye!")
        break

    if not question:
        continue

    question_embedding = embeddings_model.embed_query(question)
    scores = cosine_similarity(
        [question_embedding],
        document_embeddings,
    )[0]
    top_indices = scores.argsort()[-5:][::-1]
    context = "\n".join(documents[i] for i in top_indices)

    prompt = f"""
You are a helpful Christmas ecommerce shopping assistant.
Answer the customer's question using only the product catalog entries below.

Product catalog:
{context}

Customer question:
{question}

Guidelines:
- Recommend relevant products from the catalog and compare them when useful.
- Give prices in INR and use the listed offer price, discount, stock status,
  delivery estimate, and offer terms exactly as provided.
- Do not invent product details, offers, availability, or delivery promises.
- If the catalog does not contain the requested information, say so clearly.
- Keep the answer friendly, concise, and useful for Christmas shopping.

Answer:
"""

    response = llm.invoke(prompt)
    print("\nChatbot:", response.content)
