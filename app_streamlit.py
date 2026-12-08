import streamlit as st
import pandas as pd
import numpy as np
import torch
import difflib
from html import escape
from pathlib import Path
from threading import Lock
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from nltk.metrics import edit_distance
from transformers import T5ForConditionalGeneration, T5Tokenizer
from peft import PeftModel
import warnings
from transformers.utils import logging
import altair as alt

warnings.filterwarnings("ignore")
logging.set_verbosity_error()

# ---------------------------------------
# Page & Theme Styling
# ---------------------------------------
st.set_page_config(page_title="Grammar AI Suite", page_icon="🪶", layout="wide")
st.markdown("""
<style>
body { background-color: #f6f9fc; color: #2c3e50; }
h1, h2, h3 { color: #1a5276; }
section.main > div { border-radius: 10px; background: #ffffff; padding: 15px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------
# Cache Model Load (for fast startup!)
# ---------------------------------------
MAX_INPUT_TOKENS = 128
MAX_EVAL_ROWS = 20
MODEL_PATH = Path(__file__).resolve().parent / "grammar_model_lora"


@st.cache_resource(show_spinner="Loading the grammar model the first time…")
def load_model():
    torch.set_num_threads(2)
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    base_model = T5ForConditionalGeneration.from_pretrained(
        "google-t5/t5-small", use_safetensors=True, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base_model, MODEL_PATH).eval()
    return model, tokenizer, Lock()


def fix_grammar(sentence, max_tokens=150):
    model, tokenizer, lock = load_model()
    inputs = tokenizer("fix: " + sentence.strip(), return_tensors="pt")
    if inputs.input_ids.shape[1] > MAX_INPUT_TOKENS:
        raise ValueError("This text is too long for the model. Try a shorter sentence or paragraph.")
    with lock, torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens, num_beams=4)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


# ---------------------------------------
# Explain/Linguistic Change Function
# ---------------------------------------
def explain_changes(original, corrected):
    diff = difflib.ndiff(original.split(), corrected.split())
    added = [w[2:] for w in diff if w.startswith('+ ')]
    removed = [w[2:] for w in diff if w.startswith('- ')]
    return (
        f"**Added words:** {', '.join(added) if added else 'None'}\n"
        f"**Removed words:** {', '.join(removed) if removed else 'None'}"
    )

def highlight_changes(original, corrected):
    diff = difflib.ndiff(original.split(), corrected.split())
    html_output = " ".join([
        f"<span style='color:#d9534f;text-decoration:line-through'>{escape(w[2:])}</span>" if w.startswith('- ') else
        f"<span style='color:#28a745;font-weight:600'>{escape(w[2:])}</span>" if w.startswith('+ ') else
        escape(w[2:])
        for w in diff if not w.startswith('? ')
    ])
    return f"<div style='font-size:16px;line-height:1.6'>{html_output}</div>"

# ---------------------------------------
# Sidebar Navigation
# ---------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["🪶 Grammar Correction", "📊 Evaluation Dashboard"])
max_tokens = st.sidebar.slider("Max output tokens", min_value=50, max_value=256, value=150)
st.sidebar.markdown("### 🧠 Model Info")
st.sidebar.caption("Fine-tuned T5-Small + LoRA • CPU")
st.sidebar.caption("The first correction can take longer while the model loads.")

# ---------------------------------------
# Page 1: Grammar Correction
# ---------------------------------------
if page == "🪶 Grammar Correction":
    st.markdown("<h1 style='text-align:center;'>🪶 Grammar Correction AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Write/paste any sentence. Get fluent corrections and a side-by-side view of the changes.</p>", unsafe_allow_html=True)
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("✏️ Input Text")
        text_input = st.text_area("Enter your sentence…", key="source_text", max_chars=1000, height=250, placeholder="Type or paste text here…")
    with col2:
        st.subheader("✅ Corrected Text")
        result_box = st.empty()

    def clear_editor():
        st.session_state["source_text"] = ""
        st.session_state.pop("correction", None)

    def choose_example(example):
        st.session_state["source_text"] = example
        st.session_state["correct_example"] = True

    colA, colB, _ = st.columns([1, 1, 2])
    with colA:
        generate = st.button("✨ Fix Grammar", key="fix", help="Run the model correction")
    with colB:
        st.button("🗑️ Clear", key="clear", on_click=clear_editor)

    example_requested = st.session_state.pop("correct_example", False)
    if generate or example_requested:
        st.session_state.pop("correction", None)
        if not text_input.strip():
            st.info("Enter a sentence to correct.")
        else:
            try:
                with st.spinner("Correcting grammar…"):
                    corrected = fix_grammar(text_input, max_tokens=max_tokens)
                st.session_state["correction"] = (text_input, corrected)
            except ValueError as exc:
                st.warning(str(exc))
            except (OSError, RuntimeError):
                st.error("The model could not complete this correction. Try again in a moment.")

    if "correction" in st.session_state:
        source, corrected = st.session_state["correction"]
        result_box.text_area("Output", value=corrected, height=250, disabled=True)
        st.markdown("### 🔍 Differences")
        st.markdown(highlight_changes(source, corrected), unsafe_allow_html=True)
        st.markdown("### Word-level changes")
        st.markdown(explain_changes(source, corrected))
        st.download_button("💾 Download corrected text", corrected, "corrected.txt", "text/plain")

    st.subheader("💡 Try Examples:")
    examples = [
        "He go to school every day.",
        "The report have been submitted yesterday.",
        "She don’t likes watch movie at night.",
        "I go walk everyday to work."
    ]
    example_cols = st.columns(len(examples))
    for i, e in enumerate(examples):
        example_cols[i].button(e, on_click=choose_example, args=(e,))

# ---------------------------------------
# Page 2: Evaluation Dashboard with User Data Upload, Graphs, & Explanation
# ---------------------------------------
elif page == "📊 Evaluation Dashboard":
    st.markdown("<h1 style='text-align:center;'>📊 Evaluation Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Upload data, view metrics and professional graphs.</p>", unsafe_allow_html=True)
    st.divider()

    uploaded = st.file_uploader("Upload custom test data (CSV: columns Input,Expected)", type=["csv"])
    st.caption("Public demo: up to 20 rows. BERTScore is omitted to avoid loading a second model.")
    if uploaded:
        if uploaded.size > 100_000:
            st.error("Upload a CSV no larger than 100 KB.")
            st.stop()
        try:
            data = pd.read_csv(uploaded, dtype=str, keep_default_na=False, nrows=MAX_EVAL_ROWS + 1)
        except (ValueError, UnicodeError):
            st.error("Upload a valid UTF-8 CSV with Input and Expected columns.")
            st.stop()
        if (not {"Input", "Expected"}.issubset(data.columns) or data.empty
                or len(data) > MAX_EVAL_ROWS
                or any(not 0 < len(x.strip()) <= 1000 for x in data[["Input", "Expected"]].to_numpy().flat)):
            st.error("Use 1–20 rows with non-empty Input and Expected fields of up to 1000 characters.")
            st.stop()
        data = data[["Input", "Expected"]].copy()
    else:
        default_data = [
            {"Input": "She don't likes pizza.", "Expected": "She doesn’t like pizza."},
            {"Input": "He go to school every day.", "Expected": "He goes to school every day."},
            {"Input": "I go walk everyday to work.", "Expected": "I go for a walk every day to work."},
            {"Input": "The report have been submitted yesterday.", "Expected": "The report was submitted yesterday."}
        ]
        data = pd.DataFrame(default_data)

    st.write("### 🧾 Test Data")
    st.dataframe(data, use_container_width=True)

    run_eval = st.button("🚀 Run Evaluation")
    if run_eval:
        with st.spinner("Generating predictions and computing metrics…"):
            # Add model output and progress bar
            predictions = []
            progress = st.progress(0)
            for i, row in enumerate(data["Input"]):
                try:
                    predictions.append(fix_grammar(row))
                except ValueError as exc:
                    st.warning(f"Row {i + 1}: {exc}")
                    st.stop()
                except (OSError, RuntimeError):
                    st.error("The model could not complete the evaluation. Try again in a moment.")
                    st.stop()
                progress.progress((i+1) / len(data))
            data["Model_Output"] = predictions

            references = data["Expected"].tolist()

            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            rouge_l = float(np.mean([
                scorer.score(ref, pred)["rougeL"].fmeasure
                for ref, pred in zip(references, predictions)
            ]))
            bleu = corpus_bleu(
                [[ref.split()] for ref in references],
                [pred.split() for pred in predictions],
                smoothing_function=SmoothingFunction().method1,
            )

            # Accuracy, edit distance
            data["Exact_Match"] = data.apply(lambda x:
                x["Model_Output"].strip().lower() == x["Expected"].strip().lower(), axis=1)
            data["Edit_Distance"] = data.apply(lambda x:
                edit_distance(x["Model_Output"], x["Expected"]), axis=1)
            accuracy = data["Exact_Match"].mean() * 100

        st.success("✅ Evaluation Completed!")
        st.write("### 📋 Model Results Comparison")
        st.dataframe(data, use_container_width=True)

        # Executive Summary
        avg_edit = data["Edit_Distance"].mean()
        st.markdown(f"""
        ### 📄 Model Summary
        - **ROUGE-L:** {rouge_l:.4f}
        - **BLEU:** {bleu:.4f}
        - **Accuracy:** {accuracy:.2f}%
        - **Average Edit Distance:** {avg_edit:.2f}
        **Interpretation:**  
        ROUGE-L and BLEU measure similarity to the reference, not grammatical correctness.
        Exact-match accuracy can miss valid alternatives. Edit distance counts character changes.
        """)

        # Metrics Comparison Bar Chart (Altair)
        chart_data = pd.DataFrame({
            "Metrics": ["ROUGE-L", "BLEU", "Exact match"],
            "Values": [rouge_l, bleu, accuracy / 100]
        })
        bar_graph = alt.Chart(chart_data).mark_bar(color="#1f77b4").encode(
            x=alt.X("Metrics", sort=None),
            y="Values",
            tooltip=["Metrics", "Values"]
        ).properties(height=300)
        st.altair_chart(bar_graph, use_container_width=True)

        st.write("### 🔢 Edit Distance Per Sentence")
        st.line_chart(data[["Edit_Distance"]])

        st.write("### 🥧 Correct vs Incorrect Sentences")
        pie_data = pd.DataFrame({
            "Result": ["Correct", "Incorrect"],
            "Count": [data["Exact_Match"].sum(), len(data) - data["Exact_Match"].sum()]
        })
        pie_chart = alt.Chart(pie_data).mark_arc(innerRadius=40).encode(
            theta="Count", color="Result", tooltip=["Result", "Count"]
        ).properties(width=300, height=300)
        st.altair_chart(pie_chart, use_container_width=True)

        st.download_button("💾 Download Evaluation Report", data.to_csv(index=False),
                           "evaluation_report.csv", "text/csv")

st.markdown("<hr><center>Built with ❤️ using Streamlit, Transformers & LoRA</center>", unsafe_allow_html=True)
