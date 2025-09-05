import os
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv

# Import from tools.py
from tools import (
    get_pdf_text,
    get_text_chunks,
    get_vector_store,
    agentic_workflow
)


load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(
        page_title="Chat PDF + Agentic Workflow",
        page_icon=":books:",
        layout="wide"
    )
    st.title("📘 Chat with PDF + Agentic Workflow")

    st.sidebar.header("Upload & Process PDF Files")

    with st.sidebar:
        pdf_docs = st.file_uploader(
            "Upload your PDF files:",
            accept_multiple_files=True,
            type=["pdf"]
        )
        if st.button("Submit & Process"):
            with st.spinner("Processing your files..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.success("✅ PDFs processed and indexed successfully!")

    st.markdown("### Ask Questions :mag:")
    user_question = st.text_input(
        "Enter your question:",
        placeholder="Write any query"
    )

    if user_question:
        with st.spinner("🤖 Agent thinking..."):
            log = agentic_workflow(user_question)

        # Show agent decision
        st.markdown(f"**🔎 Agent Decision:** {log['branch']}")

 
        if log["branch"] == "RAG → LLM":
            with st.expander("📄 Retrieved Context"):
                for i, snippet in enumerate(log["context"], 1):
                    st.markdown(f"**Snippet {i}:** {snippet}...")


        st.markdown("### ✅ Final Answer")
        st.success(log["answer"])

    st.sidebar.info("**Note:** Agent decides → Tool or RAG pipeline")


if __name__ == "__main__":
    main()
