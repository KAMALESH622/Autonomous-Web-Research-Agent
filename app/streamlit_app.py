
import streamlit as st

from app.agent import run_agent

st.set_page_config(
    page_title="Autonomous Web Research Agent",
    page_icon="🤖"
)

st.title("🤖 Autonomous Web Research Agent")

st.write(
    "Research topics, analyze findings, "
    "and get AI-powered recommendations."
)

question = st.text_area(
    "Enter your research question:"
)

if st.button("Start Research"):

    if question.strip():

        with st.spinner("Agent is researching..."):

            result = run_agent(question)

        st.subheader("Research Plan")
        st.write(result["plan"])

        st.subheader("Analysis")
        st.write(result["analysis"])

        st.subheader("Decision")
        st.write(result["decision"])

        st.subheader("Final Report")
        st.markdown(result["report"])

        st.subheader("Sources")

        for item in result["search_results"]:
            st.markdown(
                f"- [{item['title']}]({item['url']})"
            )

    else:
        st.warning("Enter a research question!")
