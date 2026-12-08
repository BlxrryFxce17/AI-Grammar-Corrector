import streamlit as st
import pandas as pd
import numpy as np
import difflib
from html import escape
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from nltk.metrics import edit_distance
import altair as alt

from grammar_core import MAX_EVAL_ROWS, MAX_INPUT_CHARS, correct_grammar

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
# Explain/Linguistic Change Function
# ---------------------------------------
def explain_changes(original, corrected):
    diff = difflib.ndiff(original.split(), corrected.split())
    added = [w[2:] for w in diff if w.startswith('+ ')]
    removed = [w[2:] for w in diff if w.startswith('- ')]
    return (
        f"Added words: {', '.join(added) if added else 'None'}\n"
        f"Removed words: {', '.join(removed) if removed else 'None'}"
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
    st.markdown("Paste English text to get a suggested correction and compare the changes.")
    st.caption("Check names and meaning before using a suggestion. Avoid submitting private or confidential text.")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("✏️ Input Text")
        text_input = st.text_area("Enter your sentence…", key="source_text", max_chars=MAX_INPUT_CHARS, height=250, placeholder="Type or paste text here…")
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
                    suggestion = correct_grammar(text_input, max_tokens=max_tokens)
                st.session_state["correction"] = (text_input, suggestion.text, suggestion.notice)
            except ValueError as exc:
                st.warning(str(exc))
            except (OSError, RuntimeError):
                st.error("The model could not complete this correction. Try again in a moment.")

    if "correction" in st.session_state:
        source, corrected, notice = st.session_state["correction"]
        # A result describes one exact input. Never present it for a newer edit.
        if source != text_input:
            st.session_state.pop("correction", None)
            result_box.caption("Text changed. Select Fix Grammar to get a new suggestion.")
        else:
            result_box.text_area("Output", value=corrected, height=250, disabled=True)
            if notice:
                st.warning(notice)
            if source.strip() == corrected and not notice:
                st.info("The model suggested no changes.")
            if source.strip() != corrected:
                st.markdown("### 🔍 Differences")
                st.caption("Red is removed; green is added.")
                st.markdown(highlight_changes(source, corrected), unsafe_allow_html=True)
                st.text(explain_changes(source, corrected))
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
    st.dataframe(data, width="stretch")

    run_eval = st.button("🚀 Run Evaluation")
    if run_eval:
        with st.spinner("Generating predictions and computing metrics…"):
            # Add model output and progress bar
            predictions = []
            notices = []
            progress = st.progress(0)
            for i, row in enumerate(data["Input"]):
                try:
                    result = correct_grammar(row)
                    predictions.append(result.text)
                    notices.append(result.notice or "")
                except ValueError as exc:
                    st.warning(f"Row {i + 1}: {exc}")
                    st.stop()
                except (OSError, RuntimeError):
                    st.error("The model could not complete the evaluation. Try again in a moment.")
                    st.stop()
                progress.progress((i+1) / len(data))
            data["Model_Output"] = predictions
            data["Notice"] = notices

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
                x["Model_Output"].strip() == x["Expected"].strip(), axis=1)
            data["Edit_Distance"] = data.apply(lambda x:
                edit_distance(x["Model_Output"], x["Expected"]), axis=1)
            exact_match = data["Exact_Match"].mean() * 100

        st.success("✅ Evaluation Completed!")
        st.write("### 📋 Model Results Comparison")
        st.dataframe(data, width="stretch")

        # Executive Summary
        avg_edit = data["Edit_Distance"].mean()
        st.markdown(f"""
        ### 📄 Model Summary
        - **ROUGE-L:** {rouge_l:.4f}
        - **BLEU:** {bleu:.4f}
        - **Exact match:** {exact_match:.2f}%
        - **Average Edit Distance:** {avg_edit:.2f}
        **Interpretation:**  
        ROUGE-L and BLEU measure similarity to the reference, not grammatical correctness.
        Exact match can miss valid alternatives. Edit distance counts character changes.
        """)

        # Metrics Comparison Bar Chart (Altair)
        chart_data = pd.DataFrame({
            "Metrics": ["ROUGE-L", "BLEU", "Exact match"],
            "Values": [rouge_l, bleu, exact_match / 100]
        })
        bar_graph = alt.Chart(chart_data).mark_bar(color="#1f77b4").encode(
            x=alt.X("Metrics", sort=None),
            y="Values",
            tooltip=["Metrics", "Values"]
        ).properties(height=300)
        st.altair_chart(bar_graph, width="stretch")

        st.write("### 🔢 Edit Distance Per Sentence")
        st.line_chart(data[["Edit_Distance"]])

        st.write("### 🥧 Exact matches and other outputs")
        pie_data = pd.DataFrame({
            "Result": ["Exact match", "Different from reference"],
            "Count": [data["Exact_Match"].sum(), len(data) - data["Exact_Match"].sum()]
        })
        pie_chart = alt.Chart(pie_data).mark_arc(innerRadius=40).encode(
            theta="Count", color="Result", tooltip=["Result", "Count"]
        ).properties(width=300, height=300)
        st.altair_chart(pie_chart, width="stretch")

        st.download_button("💾 Download Evaluation Report", data.to_csv(index=False),
                           "evaluation_report.csv", "text/csv")

st.markdown("<hr><center>Built with ❤️ using Streamlit, Transformers & LoRA</center>", unsafe_allow_html=True)
