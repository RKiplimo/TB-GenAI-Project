
"""
app.py
------
Simple UI for querying TB data using local RAG pipeline
"""

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -------------------------------
# Cache heavy components
# -------------------------------
@st.cache_resource
def load_llm():
    model_name = "google/flan-t5-base"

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


@st.cache_resource
def load_retriever():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore.as_retriever(search_kwargs={"k": 5})


@st.cache_resource
def build_chain():
    llm = load_llm()
    retriever = load_retriever()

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
# UI
# -------------------------------
st.set_page_config(page_title="TB GenAI Assistant", layout="wide")

st.title("🧠 TB GenAI Assistant")
st.markdown("Ask questions about TB case records using AI")

# Input
question = st.text_input("Enter your question:")

# Run query
if st.button("Ask"):
    if question.strip() == "":
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            chain = build_chain()
            response = chain.invoke(question)

        st.subheader("💡 Answer")
        st.write(response)


# -------------------------------
# Optional: Example questions
# -------------------------------
st.markdown("### 🔎 Example Questions")
examples = [
    "Summarize TB cases by county",
    "Show treatment outcomes for Kabarnet Sub-County",
    "List common patient characteristics"
]

for ex in examples:
    if st.button(ex):
        with st.spinner("Thinking..."):
            chain = build_chain()
            response = chain.invoke(ex)

        st.subheader("💡 Answer")
        st.write(response)