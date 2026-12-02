from pathlib import Path
import streamlit as st

from src.assistant_core import load_bundle, retrieve, citation_for

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "artifacts" / "assistant_bundle.pt"
VECTORIZER_PATH = ROOT / "artifacts" / "tfidf_vectorizer.joblib"

st.set_page_config(page_title="Emergency Procedures Assistant", page_icon="🛟", layout="wide")
st.title("Emergency Procedures Assistant")
st.caption("A document-grounded PyTorch retrieval demo")

st.warning(
    "Safety notice: this is an academic prototype, not an emergency-response service. "
    "The PDFs come from different institutions and dates. Follow your own institution's "
    "current emergency plan and local emergency services. In an actual emergency, contact "
    "the appropriate emergency number immediately."
)

if not BUNDLE_PATH.exists() or not VECTORIZER_PATH.exists():
    st.error("Model files were not found. Run all cells in the notebook first to create the artifacts.")
    st.stop()

@st.cache_resource
def get_assistant():
    return load_bundle(BUNDLE_PATH, VECTORIZER_PATH)

model, chunks, vectorizer, threshold, config = get_assistant()
st.sidebar.header("About this demo")
st.sidebar.write("The assistant ranks passages from the uploaded PDFs. It does not generate new safety instructions.")
st.sidebar.write(f"Indexed passages: {len(chunks)}")
st.sidebar.write(f"Evidence threshold: {threshold:.3f} (ranking score, not a probability)")
st.sidebar.write("Primary source: Lee College Emergency Procedures Guidelines (2025–2026).")
st.sidebar.write("Other uploaded guides are supplementary and may describe different institutions.")

examples = [
    "What should I do if a fire occurs on campus?",
    "How should I respond to a hazardous materials spill?",
    "What should I do during an active shooter situation?",
    "How do I report a medical emergency?",
    "What should I do if I find a suspicious package?",
]
st.markdown("**Example questions**")
cols = st.columns(2)
for i, example in enumerate(examples):
    with cols[i % 2]:
        if st.button(example, use_container_width=True):
            st.session_state["question"] = example

question = st.text_area(
    "Enter your question in English",
    key="question",
    height=90,
    placeholder="Example: What should I do if a fire occurs on campus?",
)

if st.button("Find guidance", type="primary"):
    result = retrieve(question, model, chunks, vectorizer, threshold=threshold, top_k=3)
    if not result["supported"]:
        st.error(
            "I cannot find a reliable answer in the uploaded documents. "
            "I will not invent emergency instructions. Consult your institution's current "
            "emergency plan or contact local emergency services."
        )
        with st.expander("Closest passages checked"):
            for item in result["results"]:
                st.markdown(f"**{citation_for(item)}**")
                st.caption(f"Ranking score: {item['relevance_score']:.3f} (not a probability)")
                st.write(item["text"])
    else:
        st.success("Relevant source passages found. Review the source and page before acting.")
        st.info(
            "The excerpts below are copied from the documents. They are not rewritten or "
            "personalized instructions, and a matching passage may not answer every detail of your question."
        )
        for rank, item in enumerate(result["results"], start=1):
            with st.container(border=True):
                st.markdown(f"**Evidence {rank}: {item.get('page_heading') or 'Relevant passage'}**")
                st.caption(citation_for(item))
                st.caption(f"Ranking score: {item['relevance_score']:.3f} (not a probability)")
                st.write(item["text"])
                st.caption(f"Source role: {item['source_role']}")

st.divider()
st.caption(
    "Project prototype. Sources retain their institution names and physical PDF page numbers; "
    "the Lee College guide is treated as the primary source as required by the assignment."
)
