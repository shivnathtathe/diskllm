"""Minimal long-context RAG example for DiskLLM.

This keeps retrieval deliberately simple so the example has no vector database
dependency. Start DiskLLM before running it:
    diskllm run qwen2.5:7b --ctx 65536 --headless
"""

from openai import OpenAI


DOCUMENTS = [
    "DiskLLM stores llama.cpp KV cache pages in an SSD-backed mmap file.",
    "The CLI exposes pull, run, chat, bench, list, rm, and sessions commands.",
    "Persistent sessions are saved under ~/.diskllm/sessions as mmap files.",
    "The OpenAI-compatible API is available at http://127.0.0.1:8080/v1.",
]


def score(query, document):
    query_terms = {term.strip(".,!?;:").lower() for term in query.split()}
    doc_terms = {term.strip(".,!?;:").lower() for term in document.split()}
    return len(query_terms & doc_terms)


def retrieve(query, limit=3):
    ranked = sorted(DOCUMENTS, key=lambda doc: score(query, doc), reverse=True)
    return ranked[:limit]


def main():
    query = "How does DiskLLM persist long context?"
    context = "\n".join(f"- {doc}" for doc in retrieve(query))
    client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="diskllm")
    response = client.chat.completions.create(
        model="diskllm",
        messages=[
            {
                "role": "system",
                "content": "Answer using only the provided context. Be concise.",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
        max_tokens=200,
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
