import streamlit as st
import requests
import uuid
import json
import os

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Document QA System", layout="wide")

st.title("Document Information Extraction & QA System")

st.sidebar.header("Upload Document")

# Add tabs for different input methods
tab1, tab2 = st.sidebar.tabs(["📝 Text Input", "📷 Image Upload"])

with tab1:
    doc_id_text = st.text_input("Document ID", value=str(uuid.uuid4())[:8], key="text_doc_id")
    raw_text = st.text_area("OCR Text of Receipt", height=200, value="Burger King\nMain Street\nDate: 01-Jan-2023\nOrder #12\nBurger: $5.00\nFries: $2.00\nTotal Amount: $7.00")
    
    if st.button("Extract from Text"):
        if not raw_text:
            st.error("Please enter some text")
        else:
            with st.spinner("Extracting..."):
                try:
                    res = requests.post(f"{API_URL}/extract", data={"text": raw_text, "doc_id": doc_id_text})
                    if res.status_code == 200:
                        st.session_state["doc_id"] = doc_id_text
                        st.session_state["extracted_data"] = res.json()["data"]
                        st.success("Extracted and saved!")
                    else:
                        st.error(f"Error: {res.text}")
                except Exception as e:
                    st.error(f"Failed to connect to API backend: {e}")

with tab2:
    doc_id_image = st.text_input("Document ID", value=str(uuid.uuid4())[:8], key="image_doc_id")
    uploaded_file = st.file_uploader("Upload Receipt Image", type=["jpg", "jpeg", "png", "bmp"])
    
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Receipt", use_column_width=True)
    
    if st.button("Extract from Image"):
        if uploaded_file is None:
            st.error("Please upload an image file")
        else:
            with st.spinner("Processing image and extracting..."):
                try:
                    # Prepare the file for upload
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {"doc_id": doc_id_image}
                    
                    res = requests.post(f"{API_URL}/extract-image", files=files, data=data)
                    if res.status_code == 200:
                        response_data = res.json()
                        st.session_state["doc_id"] = doc_id_image
                        st.session_state["extracted_data"] = response_data["extracted_data"]
                        st.session_state["ocr_text"] = response_data["ocr_text"]
                        st.success("Image processed and data extracted!")
                    else:
                        st.error(f"Error: {res.text}")
                except Exception as e:
                    st.error(f"Failed to connect to API backend: {e}")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Extracted JSON Data")
    if "extracted_data" in st.session_state:
        st.json(st.session_state["extracted_data"])
    else:
        st.info("No data extracted yet. Upload a receipt image or enter text and click 'Extract'.")

    # Show OCR text if available
    if "ocr_text" in st.session_state:
        st.subheader("OCR Extracted Text")
        st.text_area("Text extracted from image:", value=st.session_state["ocr_text"], height=150, disabled=True)

with col2:
    st.subheader("Question Answering")
    question = st.text_input("Ask a question about the document:")
    if st.button("Query"):
        if "doc_id" not in st.session_state:
            st.error("Extract a document first!")
        elif not question:
            st.warning("Please enter a question.")
        else:
            with st.spinner("Answering..."):
                payload = {"document_id": st.session_state["doc_id"], "question": question}
                try:
                    res = requests.post(f"{API_URL}/query", json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        ans = data["answer"]
                        st.success(f"**Answer:** {ans}")
                        with st.expander("Grounded Context (extracted data)"):
                            st.json(data.get("grounded_context", {}))
                    else:
                        st.error(f"Error: {res.text}")
                except Exception as e:
                    st.error(f"Failed to connect to API backend: {e}")
