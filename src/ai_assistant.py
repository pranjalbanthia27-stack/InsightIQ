import hashlib
import pandas as pd
import streamlit as st

from src.conversation_memory import ConversationMemory
from src.agent_engine import AgentEngine
from src.llm_provider import LLMProvider


def render_ai_assistant(df):

    st.header("InsightIQ AI Assistant")

    st.caption(
        "Intelligent conversational data analytics."
    )

    if df.empty:
        st.warning("Please upload a valid dataset.")
        return

    # Reset conversation when dataset changes
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(
            df, index=True
        ).values.tobytes()
        + repr(list(df.columns)).encode()
        + repr(list(df.dtypes)).encode()
    ).hexdigest()

    if st.session_state.get(
        "ai_dataset_id"
    ) != fingerprint:

        st.session_state.ai_dataset_id = fingerprint
        st.session_state.ai_messages = []
        st.session_state.ai_previous_question = ""


    # AI mode selection
    mode = st.radio(
        "Choose AI Mode",
        ["API-Free", "LLM-Powered"],
        horizontal=True,
        key="insightiq_ai_mode"
    )

    use_llm = False
    provider = None

    if mode == "API-Free":

        st.success("API-free AI mode is active.")

        st.caption(
            "Questions are processed locally "
            "without external AI requests."
        )

    else:

        try:
            provider = LLMProvider()
            available = provider.is_available()
        except Exception:
            available = False

        if available:
            st.info(
                "LLM credentials configured. "
                "Automatic fallback is enabled."
            )
        else:
            st.warning(
                "LLM credentials are not configured. "
                "API-free fallback will be used."
            )

        st.caption(
            "LLM mode may send your question, "
            "conversation-resolved question and "
            "dataset column names and types to Groq. "
            "Dataset rows are not sent automatically."
        )

        consent = st.checkbox(
            "I consent to sharing this information "
            "with the external AI provider.",
            key=f"ai_privacy_consent_{fingerprint}"
        )

        use_llm = available and consent

        if not consent:
            st.info(
                "API-free mode will be used "
                "until consent is provided."
            )

    # Clear conversation
    if st.button(
        "Clear Conversation",
        key="clear_ai_chat"
    ):
        st.session_state.ai_messages = []
        st.session_state.ai_previous_question = ""

    # Example questions
    with st.expander("Example Questions"):

        st.markdown("""
- How many rows are there?
- Show first 10 records
- What is the average salary?
- What is the total salary?
- Average salary by department
- Which department has the highest average salary?
        """)

        st.caption(
            "Use column names from your uploaded dataset."
        )

    question = st.chat_input(
        "Ask a question about your dataset...",
        key="insightiq_chat"
    )

    if question:

        st.session_state.ai_messages.append({
            "role": "user",
            "content": question
        })

        with st.spinner("Analyzing your question..."):

            try:
                agent = AgentEngine(
                    df,
                    use_llm=use_llm,
                    provider=provider
                )

                memory = ConversationMemory(df)

                previous = st.session_state.get(
                    "ai_previous_question", ""
                )

                resolved_question = memory.resolve(
                    question, previous
                )

                response = agent.ask(resolved_question)

                response["requested_mode"] = mode

                if response.get("status") == "success":
                    st.session_state.ai_previous_question = (
                        resolved_question
                    )

                if resolved_question != question:
                    response["resolved_question"] = (
                        resolved_question
                    )

            except Exception:
                response = {
                    "status": "error",
                    "answer": "Unable to analyze this dataset."
                }

        st.session_state.ai_messages.append({
            "role": "assistant",
            "content": response
        })

        # Limit stored conversation size
        st.session_state.ai_messages = (
            st.session_state.ai_messages[-20:]
        )

    # Display conversation history
    for i, message in enumerate(
        st.session_state.ai_messages
    ):

        with st.chat_message(message["role"]):

            if message["role"] == "user":
                st.text(message["content"])
                continue

            response = message["content"]

            st.text(response["answer"])

            # Display execution mode
            actual_mode = response.get("mode")

            if actual_mode:
                st.caption(
                    f"Execution mode: {actual_mode}"
                )

            # Display fallback notification
            if (
                response.get("requested_mode") == "LLM-Powered"
                and actual_mode == "API-free"
            ):
                st.info(
                    "API-free fallback was used "
                    "for this response."
                )

            if response.get("resolved_question"):
                st.caption(
                    "Interpreted question: "
                    + response["resolved_question"]
                )

            # Generated SQL
            if response.get("sql"):

                with st.expander("Generated SQL"):
                    st.code(
                        response["sql"],
                        language="sql"
                    )

            if response.get("status") == "success":

                result= response["result"]

                st.dataframe(
                    result,
                    width="stretch"
                )

                st.caption(
                    f"Execution time: "
                    f"{response['execution_time']:.4f}s"
                )

                # Automatic chart for grouped results
                if (
                    1 < len(result) <= 50
                    and len(result.columns) == 2
                    and pd.api.types.is_numeric_dtype(
                        result.iloc[:, 1]
                    )
                ):
                    st.bar_chart(
                        result,
                        x=result.columns[0],
                        y=result.columns[1]
                    )

                # CSV download
                st.download_button(
                    "Download Query Result",
                    result.to_csv(index=False),
                    file_name="ai_query_result.csv",
                    mime="text/csv",
                    key=f"ai_download_{i}"
                )

            # Retrieved context
            if response.get("context"):

                with st.expander("Retrieved Context"):
                    st.text(response["context"])
