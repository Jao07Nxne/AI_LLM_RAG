import streamlit as st
from pypdf import PdfReader

# === Local LLM ===
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from auto_gptq import AutoGPTQForCausalLM
from langchain_community.llms import HuggingFacePipeline

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
import torch
import urllib.parse
from pathlib import Path


# ---------- I/O ----------
def read_pdf(file):
    text = ""
    reader = PdfReader(file)
    for page in reader.pages:
        text += page.extract_text() or ""   # กัน None
    return text


def read_txt(file):
    text = str(file.getvalue())
    return text.replace("\\n", " \\n ").replace("\\r", " \\r ")


# ---------- Split ----------
def split_doc(document, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_text(document)
    return splitter.create_documents(chunks)


# ---------- Embedding & Vector store ----------
def embedding_storing(model_name, split, create_new_vs, existing_vector_store, new_vs_name):
    if create_new_vs is None:
        return
    if not split:
        st.error("No document chunks to embed. Please check your document or chunking settings.")
        return

    # ใช้ CPU สำหรับ embedding เสมอ เพื่อป้องกัน CUDA OOM
    embeddings = HuggingFaceInstructEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu", "trust_remote_code": True}
    )
    db = FAISS.from_documents(split, embeddings)

    # percent-encode the new_vs_name so the filesystem path is ASCII-safe
    safe_name = urllib.parse.quote(str(new_vs_name), safe='')
    save_dir = Path("vector store") / safe_name

    if create_new_vs is True:
        # create the directory and save the new index there
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            st.error(f"Could not create directory {save_dir}: {e}")
            raise

        # write mapping so the UI can show the original name later if needed
        try:
            (save_dir / "meta.txt").write_text(str(new_vs_name), encoding='utf-8')
        except Exception:
            # non-critical: continue even if meta can't be written
            pass

        # Try saving and report a clearer error if it fails
        try:
            db.save_local(str(save_dir))
        except Exception as e:
            st.error(f"Failed to save FAISS index to {save_dir}: {e}")
            # include a hint for common causes
            st.error("Hint: check folder permissions, antivirus locking, and path length/characters.")
            raise
    else:
        # Load existing store, merge and save into the new safe-named folder
        try:
            loaded = FAISS.load_local(
                f"vector store/{existing_vector_store}", embeddings,
                allow_dangerous_deserialization=True
            )
        except Exception as e:
            st.error(f"Failed to load existing vector store '{existing_vector_store}': {e}")
            raise

        loaded.merge_from(db)

        try:
            save_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            st.error(f"Could not create directory {save_dir}: {e}")
            raise

        try:
            (save_dir / "meta.txt").write_text(str(new_vs_name), encoding='utf-8')
        except Exception:
            pass

        try:
            loaded.save_local(str(save_dir))
        except Exception as e:
            st.error(f"Failed to save merged FAISS index to {save_dir}: {e}")
            st.error("Hint: check folder permissions, antivirus locking, and path length/characters.")
            raise

    st.success("The document has been saved.")


# ---------- Prepare RAG (LOCAL LLM) ----------
def prepare_rag_llm(
    token_unused,  # คงพารามิเตอร์ไว้ให้เข้ากับโค้ดหน้า UI แต่ไม่ใช้แล้ว
    llm_model, instruct_embeddings, vector_store_name, temperature, max_length
):
    # Embeddings (ต้องใช้รุ่นเดียวกับตอนสร้างสโตร์)
    # ใช้ CPU สำหรับ embedding เสมอ เพื่อป้องกัน CUDA OOM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = HuggingFaceInstructEmbeddings(
        model_name=instruct_embeddings,
        model_kwargs={"device": "cpu", "trust_remote_code": True}
    )

    # Resolve vector store folder: support raw name, percent-encoded safe name, or meta.txt mapping
    base_vs = Path("vector store")
    if not base_vs.exists():
        st.error(f"โฟลเดอร์ฐาน 'vector store' ไม่มีอยู่: {base_vs}. สร้างโฟลเดอร์นี้ก่อนและลองใหม่.")
        raise RuntimeError(f"Base vector store folder missing: {base_vs}")

    requested = base_vs / str(vector_store_name)
    safe_name = urllib.parse.quote(str(vector_store_name), safe='')
    safe_path = base_vs / safe_name

    resolved_path = None
    # 1) raw folder with index.faiss
    if requested.exists() and (requested / "index.faiss").exists():
        resolved_path = requested
    # 2) percent-encoded safe folder
    elif safe_path.exists() and (safe_path / "index.faiss").exists():
        resolved_path = safe_path
    else:
        # 3) search subfolders for meta.txt that contains the original name
        for p in base_vs.iterdir():
            if not p.is_dir():
                continue
            try:
                meta_file = p / "meta.txt"
                if meta_file.exists():
                    meta_text = meta_file.read_text(encoding="utf-8").strip()
                    if meta_text == str(vector_store_name) and (p / "index.faiss").exists():
                        resolved_path = p
                        break
            except Exception:
                # ignore unreadable meta files
                continue

    if resolved_path is None:
        # Provide a friendly error listing candidates
        existing = [p.name for p in base_vs.iterdir() if p.is_dir()]
        st.error(
            f"ไม่พบ vector store สำหรับชื่อ '{vector_store_name}'.\n"
            f"ลองตรวจสอบชื่อ หรือตรวจดูโฟลเดอร์ภายใน 'vector store'.\n"
            f"โฟลเดอร์ที่พบ: {existing}\n"
            "ถ้ชื่อมีตัวอักษรพิเศษ/ไทย ระบบอาจเซฟเป็นโฟลเดอร์ที่ถูกเข้ารหัสไว้ (percent-encoded)."
        )
        raise RuntimeError(f"Vector store not found: {vector_store_name}")

    # Load FAISS from the resolved path
    db = FAISS.load_local(str(resolved_path), embeddings, allow_dangerous_deserialization=True)

    # Local LLM
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(llm_model, use_fast=True, trust_remote_code=True)
    # ตรวจสอบว่าเป็นโมเดล GPTQ หรือไม่
    if "gptq" in llm_model.lower():
        model = AutoGPTQForCausalLM.from_quantized(
            llm_model,
            device=device,
            use_safetensors=True,
            trust_remote_code=True,
            inject_fused_attention=False,
            use_triton=False,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            llm_model, torch_dtype=dtype, device_map=device, trust_remote_code=True
        )
    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=int(max_length),
        temperature=float(temperature),
        do_sample=True,
    )
    llm = HuggingFacePipeline(pipeline=gen_pipe)

    memory = ConversationBufferWindowMemory(k=2, memory_key="chat_history", output_key="answer")
    convo = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=db.as_retriever(),
        return_source_documents=True,
        memory=memory,
        chain_type="stuff",
    )
    return convo


# ---------- Ask ----------
def generate_answer(question, _token_unused):
    if "conversation" not in st.session_state or st.session_state.conversation is None:
        return "Please click 'Create chatbot' first.", ["no source"]

    # ตรวจสอบและแปลง chat_history เป็น list เสมอ
    if "history" not in st.session_state or not isinstance(st.session_state.history, list):
        st.session_state.history = []

    # Normalize history into list of tuples [(role, text), ...] where role is 'Human' or 'AI'
    def _normalize_history(raw_hist):
        out = []
        for item in raw_hist:
            # tuple or list like (role, content)
            if isinstance(item, (list, tuple)) and len(item) == 2:
                r, c = item
                out.append((str(r), str(c)))
            elif isinstance(item, dict):
                role = item.get("role", "").lower()
                if role == "user":
                    out.append(("Human", item.get("content", "")))
                elif role in ("assistant", "ai", "system"):
                    out.append(("AI", item.get("content", "")))
            elif isinstance(item, str):
                # try to recover from concatenated string like 'Human: ... AI: ...'
                s = item
                try:
                    if "Human:" in s:
                        if "AI:" in s:
                            human = s.split("Human:")[-1].split("AI:")[0].strip()
                            ai = s.split("AI:")[-1].strip()
                            if human:
                                out.append(("Human", human))
                            if ai:
                                out.append(("AI", ai))
                            continue
                        else:
                            human = s.split("Human:")[-1].strip()
                            out.append(("Human", human))
                            continue
                except Exception:
                    # fallback: treat entire string as a Human message
                    out.append(("Human", s))
            else:
                # unsupported type — skip
                continue
        return out

    chat_history_for_backend = _normalize_history(st.session_state.history)

    resp = st.session_state.conversation({"question": question, "chat_history": chat_history_for_backend})
    answer = resp.get("answer", "")
    if "Helpful Answer:" in answer:
        answer = answer.split("Helpful Answer:")[-1].strip()

    # Note: do NOT mutate st.session_state.history here. The UI code is responsible for
    # keeping a dict-based display history and synchronizing backend tuples after each turn.

    sources = [d.page_content for d in resp.get("source_documents", [])] or ["no source"]
    return answer, sources
