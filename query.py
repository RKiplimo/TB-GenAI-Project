'''
"""
query.py
--------
Purpose: Query the FAISS vector store of TB case records using semantic search.
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_openai import ChatOpenAI

from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def query_tb_data(question: str) -> str:
    """
    Ask a natural language question against the FAISS vector store.
    """

    # Step 1: Load FAISS index
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever()

    # Step 2: LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Step 3: Prompt (VERY IMPORTANT for RAG quality)
    prompt = ChatPromptTemplate.from_template("""
You are a TB data assistant. Use ONLY the context below to answer.

Context:
{context}

Question:
{question}

Answer:
""")

    # Step 4: RAG pipeline (LCEL)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Step 5: Run query
    return rag_chain.invoke(question)


if __name__ == "__main__":
    questions = [
        "Summarize TB cases by county",
        "Show me treatment outcomes for Kabarnet Sub-County",
        "What percentage of patients are male vs female?",
    ]

    for q in questions:
        print(f"\n❓ Question: {q}")
        print("💡 Answer:", query_tb_data(q))

        '''

"""
query.py
--------
Purpose: Query the FAISS vector store of TB case records using semantic search
with a local Hugging Face model (no OpenAI required).
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -------------------------------
# Step 1: Local LLM
# -------------------------------
def get_local_llm():
    model_name = "google/flan-t5-base"  # upgrade to large if needed

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    generator = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0
    )

    return HuggingFacePipeline(pipeline=generator)


# -------------------------------
# Step 2: Load Vector Store
# -------------------------------
def get_retriever():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore.as_retriever(search_kwargs={"k": 5})


# -------------------------------
# Step 3: Build RAG Pipeline
# -------------------------------
def build_rag_chain():
    retriever = get_retriever()
    llm = get_local_llm()

    prompt = ChatPromptTemplate.from_template("""
You are a TB data assistant.

Use ONLY the context below to answer the question.
If the answer is not in the context, say "Not found".

Context:
{context}

Question:
{question}

Answer:
""")

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# -------------------------------
# Step 4: Query Function
# -------------------------------
def query_tb_data(question: str) -> str:
    rag_chain = build_rag_chain()
    return rag_chain.invoke(question)


# -------------------------------
# Step 5: Run Example Queries
# -------------------------------
if __name__ == "__main__":
    questions = [
        "Summarize TB cases by county",
        "Show me treatment outcomes for Kabarnet Sub-County",
        "What percentage of patients are male vs female?"
    ]

    for q in questions:
        print(f"\n❓ Question: {q}")
        print("💡 Answer:", query_tb_data(q))