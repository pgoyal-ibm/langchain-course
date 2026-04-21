import os
from dotenv import load_dotenv

load_dotenv()

from operator import itemgetter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

EMBEDDING_MODEL = "rjmalagon/gte-qwen2-1.5b-instruct-embed-f16:latest"
LLM = "lfm2.5-thinking:1.2b"

print("Initializing components...")

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
llm = ChatOllama(model=LLM)
vector_store = PineconeVectorStore(index_name=os.environ["INDEX_NAME"], embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context:
    
    {context}

    Question: {question}

    Provide a detailed answer:
    """
)

def format_docs(docs) -> str:
    """
    Formats the retrieved documents into a single string.

    Args:
        docs: The list of documents.
    Returns:
        The string containing all the documents.
    """
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query: str):
    """
    Retrieval without LangChain Retrieval Language.
    Manually retrives the documents, formats them, and generates a response.

    Limitations:
        - Manual step-by-step execution.
        - No built-in streaming support.
        - No async support without additional code.
        - Harder to compose with other chains.
        - More verbose and error-prone.

    Args:
        query: The query for which the document/chunks are to be retrieved.
    Returns:
        The retrieved document chunks for the given query.
    """
    # Step 1: Retrive the relevant documents
    docs = retriever.invoke(query)

    # Step 2: Format the documents into the context string
    context = format_docs(docs)

    # Step 3: Format the prompt with the context and question
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke LLM with formatted messages
    response = llm.invoke(messages)

    # Step 5: Return the response
    return response.content

def create_retrieval_chain_with_lcel():
    """
    Creates a retrieval chain with LangChain Expression Language (LCEL).

    Advantages over non-LCEL approach:
        - Declarative and composable: Easy to chain operators with the pipe operator (|).
        - Built-in streaming: chain.stream() works out of the box.
        - Built-in async: chain.ainvoke() and chain.astream() available.
        - Batch processing: chain.batch() for multiple inputs.
        - Type safety: Better integration with LangChain's type system.
        - Less code: More concise and readable.
        - Reusable: Chain can be saved, shared, and composed with other chains.
        - Better debugging: LangChain provides better observability tools.

    Returns:
        The LangChain chain with LCEL that can be invoked with {"question": ...}.
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context = itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )



    return retrieval_chain

    

if __name__ == "__main__":
    print("Retrieving...")

    # Query
    query = "What is Pinecone in machine learning?"

    # Without LCEL (LangChain Expression Language)
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL.")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)

    # With LCEL (LangChain Expression Language) Chain
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCEL.")
    print("=" * 70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)
