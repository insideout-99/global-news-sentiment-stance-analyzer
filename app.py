import streamlit as st
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
from collections import Counter
import os
from stance_model import build_input_text, predict_stance, STANCE_LABELS

st.set_page_config(page_title="Global News Sentiment & Stance Analyzer", layout="wide")

for file in os.listdir():
    if file.endswith(".csv"):
        dataset_file = file
        break
else:
    st.error("No CSV file found in the current directory.")
    st.stop()

df = pd.read_csv(dataset_file)
STANCE_OUTPUT_FILE = "stance_predictions.csv"


@st.cache_data(show_spinner=False)
def run_stance_analysis_cached(
    rows: int, labels: tuple[str, ...], batch_size: int
) -> pd.DataFrame:
    subset = df.head(rows).copy()
    texts = build_input_text(subset)
    predicted_labels, predicted_scores = predict_stance(
        texts=texts, labels=list(labels), batch_size=batch_size
    )
    subset["Predicted_Stance"] = predicted_labels
    subset["Stance_Confidence"] = predicted_scores
    return subset


def save_stance_results(dataframe: pd.DataFrame, path: str = STANCE_OUTPUT_FILE) -> None:
    dataframe.to_csv(path, index=False)


def load_stance_results(path: str = STANCE_OUTPUT_FILE) -> pd.DataFrame | None:
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

st.sidebar.title("Dashboard Navigation")
st.sidebar.write("Select a section to view:")
st.sidebar.subheader("Zero-shot Stance")
enable_stance = st.sidebar.checkbox("Enable stance analysis", value=False)
max_rows_for_stance = max(1, min(len(df), 2000))
default_rows_for_stance = min(max_rows_for_stance, 200)
rows_for_stance = st.sidebar.slider(
    "Rows for stance model",
    min_value=1,
    max_value=max_rows_for_stance,
    value=default_rows_for_stance,
    step=1 if max_rows_for_stance < 100 else 100,
)
stance_batch_size = st.sidebar.slider("Model batch size", 4, 32, 8, step=4)
run_stance_now = st.sidebar.button("Run stance analysis now")
save_stance_results_toggle = st.sidebar.checkbox(
    "Save stance results to CSV", value=True
)
load_saved_stance = st.sidebar.checkbox("Use saved stance CSV if available", value=True)
force_recompute_stance = st.sidebar.button("Force recompute stance")

st.title("Global News Sentiment & Stance Analyzer")
st.write(f"Using dataset: **{dataset_file}**")

st.sidebar.subheader("Dataset Overview")
with st.sidebar.expander("Preview Dataset"):

    rows_per_page = st.sidebar.number_input(
        "Rows per page", min_value=5, max_value=100, value=25, step=5
    )

    if "page" not in st.session_state:
        st.session_state.page = 1

    total_rows = len(df)
    total_pages = (total_rows + rows_per_page - 1) // rows_per_page

    start_idx = (st.session_state.page - 1) * rows_per_page
    end_idx = start_idx + rows_per_page
    st.write(df.iloc[start_idx:end_idx])

    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:
        if st.button("<"):
            st.session_state.page = max(1, st.session_state.page - 1)

    with col3:
        if st.button(">"):
            st.session_state.page = min(total_pages, st.session_state.page + 1)

    with col2:
        st.write(f"Page {st.session_state.page} of {total_pages}")

# Layout
tab1, tab2, tab3 = st.tabs(["Overview Charts", "Detailed Analysis", "Word Cloud"])

# Tab 1: Overview Charts
with tab1:
    st.header("Overview Charts")

    # Use columns to display multiple charts side-by-side
    col1, col2 = st.columns(2)

    with col1:
        # Visualization 1: Overall Bias Distribution (Pie Chart)
        st.subheader("Overall Bias Distribution (Pie Chart)")
        if "Sentiment_Bias" in df.columns:
            colors = ["#66FF66", "#FF3333", "#66B3FF"]
            bias_counts = df["Sentiment_Bias"].value_counts()
            fig = px.pie(
                names=bias_counts.index,
                values=bias_counts.values,
                color_discrete_sequence=colors,
                title="Overall Bias Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Visualization 2: Bias by Source
        st.subheader("Bias Distribution by Source")
        if "Source" in df.columns and "Sentiment_Bias" in df.columns:
            bias_source = (
                df.groupby(["Source", "Sentiment_Bias"])
                .size()
                .reset_index(name="Count")
            )
            fig = px.bar(
                bias_source,
                x="Source",
                y="Count",
                color="Sentiment_Bias",
                title="Bias Distribution by Source",
                barmode="group",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Stance Distribution by Source (Zero-shot)")
    st.caption(
        "Uses facebook/bart-large-mnli with labels: supportive, neutral, oppositional."
    )

    if enable_stance:
        if "Source" not in df.columns:
            st.warning("`Source` column is required for stance-by-source visualization.")
        else:
            if run_stance_now:
                st.session_state["run_stance_now"] = True

            if not st.session_state.get("run_stance_now", False):
                st.info(
                    "Click **Run stance analysis now** in the sidebar. "
                    "This avoids expensive reruns on every UI interaction."
                )
            else:
                try:
                    if force_recompute_stance:
                        saved_stance_df = None
                        st.info("Force recompute enabled for this run.")
                    elif load_saved_stance:
                        saved_stance_df = load_stance_results()
                    else:
                        saved_stance_df = None

                    if saved_stance_df is not None:
                        stance_df = saved_stance_df
                        st.success(
                            f"Loaded saved stance predictions from `{STANCE_OUTPUT_FILE}`."
                        )
                    else:
                        with st.spinner("Running zero-shot stance analysis..."):
                            stance_df = run_stance_analysis_cached(
                                rows=rows_for_stance,
                                labels=tuple(STANCE_LABELS),
                                batch_size=stance_batch_size,
                            )
                        if save_stance_results_toggle:
                            save_stance_results(stance_df)
                            st.success(
                                f"Saved stance predictions to `{STANCE_OUTPUT_FILE}`."
                            )

                    stance_source = (
                        stance_df.groupby(["Source", "Predicted_Stance"])
                        .size()
                        .reset_index(name="Count")
                    )
                    stance_source["Percent"] = (
                        stance_source["Count"]
                        / stance_source.groupby("Source")["Count"].transform("sum")
                        * 100
                    )

                    fig = px.bar(
                        stance_source,
                        x="Source",
                        y="Percent",
                        color="Predicted_Stance",
                        barmode="stack",
                        title="Stance Distribution by Source",
                        labels={"Percent": "Percent (%)", "Predicted_Stance": "Stance"},
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    avg_conf = stance_df["Stance_Confidence"].mean() * 100
                    st.info(
                        f"Computed on {len(stance_df)} rows. Average top-label confidence: {avg_conf:.2f}%"
                    )
                except Exception as exc:
                    st.error(
                        "Unable to run zero-shot stance model. Ensure transformer backend "
                        f"is installed in your environment. Details: {exc}"
                    )
    else:
        st.write("Enable **Zero-shot Stance** in the sidebar to generate this chart.")

# Tab 2: Detailed Analysis
with tab2:
    st.header("Detailed Analysis")

    # Use wide layout for heatmap and scatter plots
    st.subheader("Heatmap: Topics vs Sources")
    if (
        "Topic" in df.columns
        and "Source" in df.columns
        and "Sentiment_Bias" in df.columns
    ):
        heatmap_data = df.pivot_table(
            index="Topic",
            columns="Source",
            values="Sentiment_Bias",
            aggfunc="count",
            fill_value=0,
        ).reset_index()
        fig = px.imshow(
            heatmap_data.iloc[:, 1:],
            labels=dict(x="Source", y="Topic", color="Count"),
            x=heatmap_data.columns[1:],
            y=heatmap_data["Topic"],
            title="Heatmap: Topics vs Sources",
            color_continuous_scale="RdBu",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Interactive Scatter Plot
    st.subheader("Scatter Plot: Topics vs Sources by Bias")
    if (
        "Topic" in df.columns
        and "Source" in df.columns
        and "Sentiment_Bias" in df.columns
    ):
        fig = px.scatter(
            df,
            x="Topic",
            y="Source",
            color="Sentiment_Bias",
            title="Topics vs Sources by Bias",
            hover_data=["Region"] if "Region" in df.columns else None,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Choropleth Map
    st.subheader("Choropleth Map: Bias Distribution by Region")
    if "Region" in df.columns and "Sentiment_Bias" in df.columns:
        fig = px.choropleth(
            df,
            locations="Region",
            locationmode="country names",
            color="Sentiment_Bias",
            title="Bias Distribution by Region",
        )
        st.plotly_chart(fig, use_container_width=True)

# Tab 3: Word Cloud and Topic Analysis
with tab3:
    st.header("Word Cloud and Topic Analysis")

    # Use columns for word cloud and topic-specific bias distribution
    col1, col2 = st.columns([2, 1])

    with col1:
        # Word Cloud
        st.subheader("Word Cloud of Article Keywords")
        if "Keywords" in df.columns:
            text = " ".join(df["Keywords"])
            words = text.split()
            word_counts = Counter(words)
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color="white",
                colormap="Dark2",
                max_words=200,
            ).generate_from_frequencies(word_counts)
            st.image(wordcloud.to_array(), caption="Word Cloud of Articles Keywords")

    with col2:
        # Topic-Specific Bias Analysis
        st.subheader("Topic-Specific Bias Analysis")
        if (
            "Topic" in df.columns
            and "Source" in df.columns
            and "Sentiment_Bias" in df.columns
        ):
            topics = df["Topic"].unique()
            selected_topic = st.selectbox("Select a Topic", topics)
            topic_data = df[df["Topic"] == selected_topic]
            bias_source = (
                topic_data.groupby(["Source", "Sentiment_Bias"])
                .size()
                .reset_index(name="Count")
            )
            fig = px.bar(
                bias_source,
                x="Source",
                y="Count",
                color="Sentiment_Bias",
                title=f"Bias Distribution by Source for Topic: {selected_topic}",
                barmode="group",
            )
            st.plotly_chart(fig, use_container_width=True)
