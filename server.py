import os
from fastmcp import MCPServer, mcp_tool
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.docstore.document import Document
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# Load environment variables (API keys, etc.)
load_dotenv()

# 1️⃣ Initialize MCP server
mcp = MCPServer("bookbot")

# 2️⃣ Utility: Load book content (PDF or TXT)
def load_book(book_path: str) -> str:
    """Load the book content from a PDF or TXT file."""
    if book_path.endswith(".pdf"):
        reader = PdfReader(book_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    elif book_path.endswith(".txt"):
        with open(book_path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError("Unsupported file format. Use PDF or TXT.")

# Path to your book
BOOK_PATH = "book.pdf"  # or "book.txt"
book_text = load_book(BOOK_PATH)

# 3️⃣ Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    length_function=len
)
chunks = splitter.split_text(book_text)
documents = [Document(page_content=chunk) for chunk in chunks]

# 4️⃣ Create embeddings and vector store
print("Creating embeddings for the book (this may take a minute)...")
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 5️⃣ Build a RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=OpenAI(model="gpt-4o-mini"),
    retriever=retriever,
    return_source_documents=True
)

# 6️⃣ Helper: Determine relevance threshold
def is_relevant(question: str, retriever, threshold: float = 0.7) -> bool:
    """Check if question is relevant to the book using cosine similarity."""
    query_vector = embeddings.embed_query(question)
    docs_and_scores = vectorstore.similarity_search_with_score_by_vector(query_vector, k=1)
    if not docs_and_scores:
        return False
    _, score = docs_and_scores[0]
    # FAISS returns smaller distances for closer matches, so invert the logic
    relevance = 1 - (score / 2)
    return relevance >= threshold

# 7️⃣ Define MCP tool (main entrypoint)
@mcp_tool()
def ask_book(question: str) -> str:
    """
    Ask a question about the book.
    If the question is outside the book’s scope, return a polite message.
    """
    if not is_relevant(question, retriever):
        return "Sorry, I can only answer questions related to this book."

    result = qa_chain({"query": question})
    answer = result["result"]
    return f"📘 {answer}"

# 8️⃣ Run the MCP server
if __name__ == "__main__":
    print("📖 BookBot MCP Server is running...")
    print("Ask me questions about the book using your MCP client.")
    mcp.run()
