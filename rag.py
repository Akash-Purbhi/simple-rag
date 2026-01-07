## 1. Ingest PDF Files
# 2. Extract Text from PDF Files and split into small chunks
# 3. Send the chunks to the embedding model
# 4. Save the embeddings to a vector database
# 5. Perform similarity search on the vector database to find similar documents
# 6. retrieve the similar documents and present them to the user
## run pip install -r requirements.txt to install the required packages

from langchain_community.document_loaders import UnstructuredPDFLoader, OnlinePDFLoader, PyPDFLoader

doc_path = r"C:\Users\Akash\Desktop\Akash\Rag Project\Data\BOI.pdf"
model = "llama3.2"

if doc_path:
    loader = UnstructuredPDFLoader(file_path=doc_path)
    try:
        data = loader.load()
    except Exception as e:
        print(f"Unstructured loader failed: {e}")
        print("Falling back to PyPDFLoader (no poppler required)")
        try:
            loader = PyPDFLoader(file_path=doc_path)
            data = loader.load()
        except Exception as e2:
            print(f"PyPDFLoader also failed: {e2}")
            data = []
else:
    print("Upload a pdf file")
    data = []

# Preview first page if available
if data:
    content = data[0].page_content
    print(content[:100])
else:
    print("No data available to preview")

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

if data:
    # split and chunk the data 
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=300,
    )

    chunks = text_splitter.split_documents(data)
    print("Done splitting")

    if not chunks:
        print("No chunks created from document; aborting pipeline.")
        vector_db = None
    else:
        print(f"Number of chunks: {len(chunks)}")
        print(f"Example chunk: {chunks[0].page_content[:200]}")

        import ollama 
        ollama.pull("nomic-embed-text")

        embedder = OllamaEmbeddings(model="nomic-embed-text")

        try:
            vector_db = Chroma.from_documents(
                documents=chunks,
                embedding=embedder,
                collection_name="SimpleRag",
            )
            print("done adding to vector database....")
        except Exception as e:
            print(f"Failed to create vector DB: {e}")
            vector_db = None
else:
    print("No data available to build vector DB")
    vector_db = None

## === Retrieval === 
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_ollama import ChatOllama

from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever

# set up our model to use
llm = ChatOllama(model=model)

# generate multiple concise paraphrases for retrieval
QUERY_PROMPT = PromptTemplate(
    input_variables=["question"],
    template=(
        "Generate exactly five concise and diverse paraphrases of the user question. "
        "Each should be 1-2 short phrases useful for retrieval. Output exactly five lines.\n\n"
        "Original question: {question}"
    ),
)

if vector_db is not None:
    retriever = MultiQueryRetriever.from_llm(
        vector_db.as_retriever(), llm, prompt=QUERY_PROMPT
    )

    # RAG prompt (stick to context)
    template = (
        "Answer the question using ONLY the following context. If the information is not in the context, say 'I don't know'.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    prompt = ChatPromptTemplate.from_template(template)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Example query
    try:
        res = chain.invoke(input={"question": "What is in this document?"})
        print(res)
    except Exception as e:
        print(f"Failed to run RAG chain: {e}")
else:
    print("Vector DB not available; skipping retrieval.")