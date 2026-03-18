
from app.services.rag_service import RAGService

def main():
    rag = RAGService()
    chunks = rag.search("Who donated money?", top_k=3)

    print("hits:", len(chunks))
    for c in chunks:
        print(c.metadata.document_id, c.metadata.document_type, c.metadata.page_numbers)
        print(c.text[:160], "\n")

if __name__ == "__main__":
    main()

