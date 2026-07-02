import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.title("📄 PDF Retrieval Chatbot")

@st.cache_resource   
def load_database():

    pdf_path = "C:/Users/saini/OneDrive/Desktop/collab/rag_chatbot/documents/AI__pdf.pdf" 
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(pages)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(chunks, embeddings)

    return db   


db = load_database()  

question = st.text_input(
    "Ask a question from the PDF:"
)   

if question:  

    docs = db.similarity_search(
        question, k=3
    )  

    st.subheader(
        "Retrieved Information"
    ) 

    for i, doc in enumerate(docs):  
        st.write(f"### Result {i+1}")
        st.write(doc.page_content)
        
        
        """
        commend to run the chatbot=>streamlit run chatbot.py
        
          You can now view your Streamlit app in your browser.
        Local URL: http://localhost:8501
        Network URL: http://10.113.251.1:8501
        
        
        
        """