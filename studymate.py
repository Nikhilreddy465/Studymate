




import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import re
import tempfile
import os

# Set up the page
st.set_page_config(
    page_title="StudyMate - AI-Powered PDF Q&A System",
    page_icon="📚",
    layout="wide"
)

# Initialize session state variables
if 'pdf_text' not in st.session_state:
    st.session_state.pdf_text = ""
if 'chunks' not in st.session_state:
    st.session_state.chunks = []
if 'embeddings' not in st.session_state:
    st.session_state.embeddings = None
if 'faiss_index' not in st.session_state:
    st.session_state.faiss_index = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'qa_pipeline' not in st.session_state:
    st.session_state.qa_pipeline = None

# App title and description
st.title("📚 StudyMate: AI-Powered PDF Q&A System")
st.markdown("""
Welcome to StudyMate! Upload your academic PDFs (textbooks, lecture notes, research papers) and ask questions 
to get AI-powered answers directly from your study materials.
""")

# Sidebar for PDF upload
with st.sidebar:
    st.header("Upload Study Materials")
    uploaded_files = st.file_uploader(
        "Choose PDF files", 
        type="pdf", 
        accept_multiple_files=True
    )
    
    st.header("Settings")
    chunk_size = st.slider("Text Chunk Size", 200, 1000, 500, help="Size of text chunks for processing")
    
    if st.button("Process PDFs"):
        if uploaded_files:
            with st.spinner("Processing PDFs..."):
                # Extract text from all PDFs
                all_text = ""
                for uploaded_file in uploaded_files:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name
                    
                    # Extract text from PDF
                    doc = fitz.open(tmp_path)
                    text = ""
                    for page in doc:
                        text += page.get_text()
                    doc.close()
                    os.unlink(tmp_path)  # Delete temp file
                    
                    all_text += text + "\n\n"
                
                # Store extracted text
                st.session_state.pdf_text = all_text
                
                # Preprocess and chunk text
                chunks = []
                text = re.sub(r'\s+', ' ', all_text)  # Normalize whitespace
                words = text.split(' ')
                
                for i in range(0, len(words), chunk_size):
                    chunk = ' '.join(words[i:i+chunk_size])
                    chunks.append(chunk)
                
                st.session_state.chunks = chunks
                
                # Generate embeddings
                if st.session_state.model is None:
                    st.session_state.model = SentenceTransformer('all-MiniLM-L6-v2')
                
                embeddings = st.session_state.model.encode(chunks)
                st.session_state.embeddings = embeddings
                
                # Create FAISS index
                dimension = embeddings.shape[1]
                index = faiss.IndexFlatL2(dimension)
                index.add(embeddings.astype('float32'))
                st.session_state.faiss_index = index
                
                # Initialize the QA model (using a smaller model for demonstration)
                if st.session_state.qa_pipeline is None:
                    try:
                        # For demonstration, we'll use a smaller model
                        # In a real implementation, you would use IBM Watsonx's Mixtral-8x7B-Instruct
                        tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
                        model = AutoModelForCausalLM.from_pretrained("distilgpt2")
                        st.session_state.qa_pipeline = pipeline(
                            "text-generation",
                            model=model,
                            tokenizer=tokenizer
                        )
                    except Exception as e:
                        st.error(f"Error loading model: {e}")
                
                st.success(f"Processed {len(uploaded_files)} PDF(s) and created {len(chunks)} chunks!")
        else:
            st.error("Please upload at least one PDF file.")

# Main content area
if st.session_state.pdf_text:
    st.header("Ask a Question")
    
    question = st.text_input("Enter your question about the study materials:")
    
    if st.button("Get Answer") and question:
        with st.spinner("Searching for answers..."):
            # Encode the question
            question_embedding = st.session_state.model.encode([question])
            
            # Search for similar chunks
            D, I = st.session_state.faiss_index.search(
                question_embedding.astype('float32'), 
                k=3  # Get top 3 matches
            )
            
            # Retrieve the most relevant chunks
            relevant_chunks = [st.session_state.chunks[i] for i in I[0]]
            context = "\n\n".join(relevant_chunks)
            
            # Generate answer using the language model
            prompt = f"""
            Based on the following context from study materials, answer the question.
            
            Context:
            {context}
            
            Question: {question}
            
            Answer:
            """
            
            try:
                # Generate answer (using a simple approach for demonstration)
                # In a real implementation, you would use IBM Watsonx's Mixtral-8x7B-Instruct
                generated_text = st.session_state.qa_pipeline(
                    prompt,
                    max_length=len(prompt.split()) + 50,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=st.session_state.qa_pipeline.tokenizer.eos_token_id
                )[0]['generated_text']
                
                # Extract just the answer part
                answer = generated_text.replace(prompt, "").strip()
                
                # Display the answer
                st.subheader("Answer:")
                st.info(answer)
                
                # Show the context sources
                with st.expander("View source passages"):
                    for i, chunk in enumerate(relevant_chunks):
                        st.write(f"**Passage {i+1}:**")
                        st.write(chunk)
                        st.divider()
                        
            except Exception as e:
                st.error(f"Error generating answer: {e}")
    
    # Show PDF content (for debugging/verification)
    with st.expander("View extracted PDF content"):
        st.text(st.session_state.pdf_text[:5000] + "..." if len(st.session_state.pdf_text) > 5000 else st.session_state.pdf_text)

else:
    # Show instructions if no PDFs processed yet
    st.info("""
    ### How to Use StudyMate:
    1. Upload one or more PDF files using the sidebar
    2. Adjust the chunk size if needed (default is usually fine)
    3. Click 'Process PDFs' to extract and prepare the content
    4. Ask questions about your study materials in the question box
    
    ### Supported PDF Types:
    - Textbooks and academic books
    - Lecture notes and slides
    - Research papers and articles
    - Any PDF with selectable text (not scanned images)
    """)
    
    # Placeholder for demonstration purposes
    st.image("https://i.imgur.com/6M3hXW8.png", caption="StudyMate in Action", use_column_width=True)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>StudyMate - AI-Powered PDF Q&A System for Students</p>
        <p>Built with Streamlit, PyMuPDF, Sentence Transformers, FAISS, and Transformers</p>
    </div>
    """,
    unsafe_allow_html=True
)