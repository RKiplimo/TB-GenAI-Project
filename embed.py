'''
"""
embed.py
--------
Purpose: Generate embeddings for TB case text records and store them in FAISS.
"""
import langchain
from preprocess import preprocess_tb_data
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


def build_vectorstore(file_path: str) -> FAISS:
    """
    Load TB data, preprocess into text, embed, and store in FAISS.
    
    Args:
        file_path (str): Path to the TB CSV file.
    
    Returns:
        FAISS: Vector store containing embedded TB records.
    """
    # Step 1: Preprocess into text records
    #texts = preprocess_tb_data(file_path)
    texts = preprocess_tb_data(file_path)[:50]  # only first 50 records

    # Step 2: Create embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Step 3: Store in FAISS
    vectorstore = FAISS.from_texts(texts, embeddings)
    return vectorstore


if __name__ == "__main__":
    csv_path = "DSTB_Register_2025.csv"
    vectorstore = build_vectorstore(csv_path)

    print("✅ Embedding complete!")
    print(f"Vector store contains {vectorstore.index.ntotal} records.")

'''
"""
#Switch to Local Embeddings (no quota limits) but once you have open-ia token, use above script
"""
"""
embed.py
--------
Purpose: Generate embeddings for TB case text records and store them in FAISS.
"""

import pandas as pd
from preprocess import preprocess_tb_data
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings

def build_vectorstore(file_path: str) -> FAISS:
    # Step 1: Preprocess into text records
    texts = preprocess_tb_data(file_path)[:100]  # limit for testing

    # Step 2: Create embeddings using LangChain wrapper
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # Step 3: Store in FAISS
    vectorstore = FAISS.from_texts(texts, embedding=embeddings)
    return vectorstore

if __name__ == "__main__":
    csv_path = "DSTB_Register_2025.csv"
    vectorstore = build_vectorstore(csv_path)

    print("✅ Embedding complete!")
    print(f"Vector store contains {vectorstore.index.ntotal} records.")

    # Save FAISS index for query.py
    vectorstore.save_local("faiss_index")
    print("✅ FAISS index saved to disk.")





