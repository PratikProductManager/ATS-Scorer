import os
import shutil
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from langchain_nvidia_ai_endpoints import ChatNVIDIA


# -------------------------------------------------
# 1. Setup
# -------------------------------------------------

load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))

VECTOR_DB_PATH = os.path.join(working_dir, "doc_vectorstore")

# Get NVIDIA API key from Streamlit Secrets or .env
try:
    NVIDIA_API_KEY = st.secrets["NVIDIA_API_KEY"]
except (KeyError, FileNotFoundError):
    NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not NVIDIA_API_KEY:
    raise ValueError(
        "NVIDIA_API_KEY is missing. Add it to Streamlit Secrets "
        "or your .env file."
    )

os.environ["NVIDIA_API_KEY"] = NVIDIA_API_KEY


# -------------------------------------------------
# 2. Initialize Embedding Model and LLM
# -------------------------------------------------

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

llm = ChatNVIDIA(
    model="meta/llama-3.3-70b-instruct",
    temperature=0,
    api_key=NVIDIA_API_KEY
)


# -------------------------------------------------
# 3. Load Resume + ATS Guidelines into Chroma
# -------------------------------------------------

def process_documents_to_chroma(resume_file):

    try:
        documents = []

        # Resume path
        resume_path = os.path.join(working_dir, resume_file)

        # Guidelines path
        guidelines_path = os.path.join(
            working_dir,
            "ats_guidelines.txt"
        )

        # Validate files
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(
                f"Resume file not found: {resume_path}"
            )

        if not os.path.isfile(guidelines_path):
            raise FileNotFoundError(
                f"ATS guidelines file not found: {guidelines_path}"
            )

        # Load Resume
        resume_loader = PyPDFLoader(resume_path)
        documents.extend(resume_loader.load())

        # Load ATS Guidelines
        guidelines_loader = TextLoader(
            guidelines_path,
            encoding="utf-8"
        )
        documents.extend(guidelines_loader.load())

        if not documents:
            raise ValueError("No documents found.")

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=150
        )

        texts = splitter.split_documents(documents)

        if not texts:
            raise ValueError("Document splitting returned no text.")

        # Remove previous vector database
        if os.path.exists(VECTOR_DB_PATH):
            shutil.rmtree(VECTOR_DB_PATH)

        # Create Chroma vector database
        vectordb = Chroma.from_documents(
            documents=texts,
            embedding=embedding,
            persist_directory=VECTOR_DB_PATH
        )

        return "Documents processed and stored successfully!"

    except Exception as e:
        print("Error in process_documents_to_chroma:", str(e))
        raise RuntimeError(
            f"Failed to process documents: {str(e)}"
        ) from e


# -------------------------------------------------
# 4. Create ATS Evaluation Chain
# -------------------------------------------------

def create_ats_chain(retriever):

    prompt = PromptTemplate.from_template(
        """
You are an advanced Applicant Tracking System (ATS).

Evaluate the resume against the job description
using professional ATS best practices.

JOB DESCRIPTION:
{question}

RETRIEVED CONTEXT (Resume + ATS Guidelines):
{context}

Analyze the resume carefully and return:

1. ATS Compatibility Score (0-100)
2. Matching Skills
3. Missing / Non-matching Skills
4. Resume Strengths
5. Scope of Improvement
6. Formatting and ATS Compatibility Issues
7. Clear Recommendations to Improve the Resume

Scoring Guidelines:
- Relevant skills: 30 points
- Work experience: 25 points
- Education: 15 points
- Keywords: 20 points
- ATS formatting: 10 points

Do not assume skills or experience that are not present
in the resume.

Be concise, structured, accurate, and professional.
"""
    )

    ats_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return ats_chain


# -------------------------------------------------
# 5. Evaluate Resume Against Job Description
# -------------------------------------------------

def evaluate_resume(job_description):

    try:

        if not os.path.exists(VECTOR_DB_PATH):
            raise FileNotFoundError(
                "Vector database not found. "
                "Please upload and process your resume first."
            )

        if not job_description or not job_description.strip():
            raise ValueError(
                "Please provide a valid job description."
            )

        # Load existing Chroma database
        vectordb = Chroma(
            persist_directory=VECTOR_DB_PATH,
            embedding_function=embedding
        )

        # Create retriever
        retriever = vectordb.as_retriever(
            search_kwargs={"k": 6}
        )

        # Create ATS chain
        ats_chain = create_ats_chain(retriever)

        # Generate evaluation
        result = ats_chain.invoke(job_description)

        return result

    except Exception as e:
        print("Error in evaluate_resume:", str(e))
        raise RuntimeError(
            f"Resume evaluation failed: {str(e)}"
        ) from e
