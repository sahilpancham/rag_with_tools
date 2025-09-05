import requests
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate



def get_pdf_text(pdf_docs):
    """Extract text from uploaded PDFs."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


def get_text_chunks(text):
    """Split text into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=100
    )
    return text_splitter.split_text(text)


def get_vector_store(text_chunks):
    """Save chunks into FAISS vector DB."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")


def get_conversational_chain():
    """Set up conversational QA chain with Gemini."""
    prompt_template = """
    Answer the question as detailed as possible from the provided context.
    If the answer is not in the provided context, just say
    "answer is not available in the context."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", temperature=0.3)
    prompt = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain



def calculator_tool(query: str):
    """Very simple calculator using eval (safe subset)."""
    try:
        expr = query.lower().replace("calculate", "").strip()
        result = eval(expr, {"__builtins__": {}})
        return f"🧮 Result: {result}"
    except Exception:
        return "❌ Could not calculate expression."


def dictionary_tool(query: str):
    """Fetch word definition using Free Dictionary API."""
    try:
        word = query.lower().replace("define", "").strip()
        url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}"
        res = requests.get(url)

        if res.status_code != 200:
            return f"❌ Could not find definition for '{word}'."

        data = res.json()[0]
        meaning = data["meanings"][0]["definitions"][0]["definition"]
        return f"📖 {word}: {meaning}"
    except Exception as e:
        return f"❌ Dictionary error: {str(e)}"



def agentic_workflow(user_question):
    """Decide which tool or pipeline to use based on keywords."""
    decision_log = {}

    # Calculator
    if "calculate" in user_question.lower():
        decision_log["branch"] = "Calculator Tool"
        decision_log["context"] = "N/A"
        decision_log["answer"] = calculator_tool(user_question)
        return decision_log

    # Dictionary
    if "define" in user_question.lower():
        decision_log["branch"] = "Dictionary Tool"
        decision_log["context"] = "N/A"
        decision_log["answer"] = dictionary_tool(user_question)
        return decision_log

    # Otherwise → RAG pipeline
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    new_db = FAISS.load_local(
        "faiss_index", embeddings, allow_dangerous_deserialization=True
    )
    docs = new_db.similarity_search(user_question, k=3)

    decision_log["branch"] = "RAG → LLM"
    decision_log["context"] = [d.page_content[:200] for d in docs]

    chain = get_conversational_chain()
    response = chain(
        {"input_documents": docs, "question": user_question}, return_only_outputs=True
    )

    decision_log["answer"] = response["output_text"]
    return decision_log
