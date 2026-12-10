
import os
import shutil
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from langchain_groq import ChatGroq


# =================================================
# 1. SETUP
# =================================================

load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))

VECTOR_DB_PATH = os.path.join(
    working_dir,
    "doc_vectorstore"
)


# =================================================
# 2. GROQ API KEY CONFIGURATION
# =================================================

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. "
        "Please add it to Streamlit Secrets or your .env file."
    )


# =================================================
# 3. INITIALIZE EMBEDDING MODEL
# =================================================

@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


embedding = load_embedding_model()


# =================================================
# 4. INITIALIZE GROQ LLM
# =================================================

@st.cache_resource
def load_llm():

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=GROQ_API_KEY
    )


llm = load_llm()


# =================================================
# 5. PROCESS RESUME AND ATS GUIDELINES
# =================================================

def process_documents_to_chroma(resume_file):

    try:

        documents = []

        # Resume file path
        resume_path = os.path.join(
            working_dir,
            os.path.basename(resume_file)
        )

        # Guidelines file path
        guidelines_path = os.path.join(
            working_dir,
            "ats_guidelines.txt"
        )

        # Validate resume
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(
                "Uploaded resume file not found."
            )

        # Validate guidelines
        if not os.path.isfile(guidelines_path):
            raise FileNotFoundError(
                "ats_guidelines.txt file not found."
            )

        # Load PDF resume
        resume_loader = PyPDFLoader(resume_path)

        resume_documents = resume_loader.load()

        if not resume_documents:
            raise ValueError(
                "Unable to extract text from the uploaded PDF."
            )

        documents.extend(resume_documents)

        # Load ATS guidelines
        guidelines_loader = TextLoader(
            guidelines_path,
            encoding="utf-8"
        )

        documents.extend(guidelines_loader.load())

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=150
        )

        texts = splitter.split_documents(documents)

        if not texts:
            raise ValueError(
                "No text chunks generated from documents."
            )

        # Remove previous vector database
        if os.path.exists(VECTOR_DB_PATH):
            shutil.rmtree(VECTOR_DB_PATH)

        # Create ChromaDB
        Chroma.from_documents(
            documents=texts,
            embedding=embedding,
            persist_directory=VECTOR_DB_PATH
        )

        return "Resume and ATS guidelines processed successfully!"

    except Exception as e:

        print("Document Processing Error:", repr(e))

        raise RuntimeError(
            f"Document processing failed: {str(e)}"
        ) from e


# =================================================
# 6. CREATE ATS EVALUATION CHAIN
# =================================================

def create_ats_chain(retriever):

    prompt = PromptTemplate.from_template(

        """
You are an advanced Applicant Tracking System (ATS).

Your task is to evaluate a candidate's resume against
the provided job description.

JOB DESCRIPTION:
{question}

RETRIEVED RESUME AND ATS GUIDELINES:
{context}

EVALUATION REQUIREMENTS:

Analyze the resume and generate a professional ATS report.

Include the following sections:

1. ATS Compatibility Score (0-100)

2. Matching Skills
   Identify skills that match the job description.

3. Missing Skills
   Identify important skills required by the job
   description that are absent from the resume.

4. Resume Strengths
   Highlight the candidate's strongest qualifications.

5. Work Experience Analysis
   Evaluate the relevance of the candidate's experience.

6. Education Analysis
   Evaluate educational qualifications.

7. ATS Formatting Issues
   Identify formatting and readability problems.

8. Improvement Recommendations
   Provide practical suggestions to improve the resume.

SCORING CRITERIA:

- Relevant Skills: 30 points
- Work Experience: 25 points
- Education: 15 points
- Job Description Keywords: 20 points
- ATS Formatting: 10 points

IMPORTANT RULES:

- Calculate the score out of 100.
- Do not invent qualifications or experience.
- Base your evaluation only on the retrieved resume content.
- Distinguish between missing information and confirmed
  lack of a qualification.
- Provide specific recommendations.
- Do not award points without supporting evidence.

Return the report in a clear, structured format.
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


# =================================================
# 7. EVALUATE RESUME AGAINST JOB DESCRIPTION
# =================================================

def evaluate_resume(job_description):

    try:

        # Validate job description
        if not job_description or not job_description.strip():

            raise ValueError(
                "Please enter a valid job description."
            )

        # Validate vector database
        if not os.path.isdir(VECTOR_DB_PATH):

            raise FileNotFoundError(
                "Resume vector database not found. "
                "Please upload your resume again."
            )

        # Load ChromaDB
        vectordb = Chroma(
            persist_directory=VECTOR_DB_PATH,
            embedding_function=embedding
        )

        # Check whether documents exist
        if vectordb._collection.count() == 0:

            raise ValueError(
                "Vector database is empty. "
                "Please upload your resume again."
            )

        # Create retriever
        retriever = vectordb.as_retriever(
            search_kwargs={"k": 6}
        )

        # Create ATS chain
        ats_chain = create_ats_chain(retriever)

        # Generate ATS evaluation
        result = ats_chain.invoke(
            job_description.strip()
        )

        return result

    except Exception as e:

        print("ATS Evaluation Error:", repr(e))

        raise RuntimeError(
            f"Resume evaluation failed: {str(e)}"
        ) from e
