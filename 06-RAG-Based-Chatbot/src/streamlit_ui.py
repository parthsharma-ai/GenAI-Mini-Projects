
def format_citations(citations):
    """Convert citation metadata into readable source labels."""
    if not isinstance(citations, list):
        raise TypeError("citations must be a list")

    formatted = []

    for citation in citations:
        if not isinstance(citation, dict):
            continue

        source = citation.get("source", "Unknown source")
        details = [str(source)]

        for field, label in (
            ("page", "Page"),
            ("sheet", "Sheet"),
            ("table", "Table"),
        ):
            if citation.get(field) is not None:
                details.append(f"{label} {citation[field]}")

        formatted.append(" | ".join(details))

    return formatted


def format_session_label(session):
    """Format session information for the sidebar."""
    if not isinstance(session, dict):
        raise TypeError("session must be a dictionary")

    session_id = session.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Session must have a valid session_id")

    title = session.get("title") or "New Chat"
    return title.strip()


def get_display_history(history):
    """Convert stored messages into UI-friendly message dictionaries."""
    if not isinstance(history, list):
        raise TypeError("history must be a list")

    display_messages = []

    for message in history:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if role not in {"user", "assistant"}:
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        display_messages.append({
            "role": role,
            "content": content,
        })

    return display_messages


def get_session_title_from_query(query, max_length=35):
    """Generate a short session title from the first question."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")

    if (
        not isinstance(max_length, int)
        or isinstance(max_length, bool)
        or max_length <= 0
    ):
        raise ValueError("max_length must be a positive integer")

    query = query.strip()

    if not query:
        return "New Chat"

    if len(query) <= max_length:
        return query

    return query[:max_length - 3].rstrip() + "..."


def render_streamlit_app(
    st,
    chatbot_engine,
    session_manager,
    response_validator=None,
    document_processor=None,
):
    """Render the Streamlit chatbot interface.

    document_processor is an optional callable accepting a list
    of uploaded Streamlit files. It is connected during integration.
    """
    st.set_page_config(
        page_title="RAG-Based Chatbot",
        page_icon="💬",
        layout="wide",
    )

    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None

    if "rename_session_id" not in st.session_state:
        st.session_state.rename_session_id = None

    st.title("RAG-Based Chatbot")
    st.caption(
        "Ask questions about your documents using Retrieval-Augmented Generation."
    )

    with st.sidebar:
        st.header("Chat Sessions")

        if st.button("＋ New Chat", use_container_width=True):
            session = session_manager.create_session()
            st.session_state.current_session_id = session["session_id"]
            st.session_state.rename_session_id = None
            st.rerun()

        sessions = session_manager.list_sessions()

        if not sessions:
            st.info("No conversations yet. Start a new chat.")

        for session in sessions:
            session_id = session["session_id"]
            title = format_session_label(session)

            col1, col2 = st.columns([4, 1])

            with col1:
                if st.button(
                    title,
                    key=f"open_{session_id}",
                    use_container_width=True,
                ):
                    st.session_state.current_session_id = session_id
                    st.session_state.rename_session_id = None
                    st.rerun()

            with col2:
                if st.button(
                    "⋯",
                    key=f"options_{session_id}",
                    help="Rename or delete this conversation",
                ):
                    if st.session_state.rename_session_id == session_id:
                        st.session_state.rename_session_id = None
                    else:
                        st.session_state.rename_session_id = session_id

            if st.session_state.rename_session_id == session_id:
                new_title = st.text_input(
                    "Conversation title",
                    value=title,
                    key=f"rename_input_{session_id}",
                )

                if st.button("Save title", key=f"save_rename_{session_id}"):
                    if new_title.strip():
                        session_manager.rename_session(
                            session_id,
                            new_title,
                        )
                        st.session_state.rename_session_id = None
                        st.rerun()
                    else:
                        st.warning("Title cannot be empty.")

                if st.button(
                    "Delete conversation",
                    key=f"delete_{session_id}",
                ):
                    session_manager.delete_session(session_id)

                    if st.session_state.current_session_id == session_id:
                        st.session_state.current_session_id = None

                    st.session_state.rename_session_id = None
                    st.rerun()

        st.divider()
        st.subheader("Upload Documents")

        uploaded_files = st.file_uploader(
            "Choose PDF, TXT, DOCX, CSV or XLSX files",
            type=["pdf", "txt", "docx", "csv", "xlsx"],
            accept_multiple_files=True,
        )

        if st.button(
            "Process Documents",
            disabled=not uploaded_files or document_processor is None,
            use_container_width=True,
        ):
            try:
                with st.spinner("Processing documents..."):
                    processed_count = document_processor(uploaded_files)

                st.success(
                    f"Document processing completed: {processed_count}"
                )
            except Exception as error:
                st.error(f"Document processing failed: {error}")

        if uploaded_files and document_processor is None:
            st.info(
                "Document ingestion will be enabled during final integration."
            )

    current_session_id = st.session_state.current_session_id

    if (
        current_session_id is None
        or not session_manager.session_exists(current_session_id)
    ):
        st.info("Create a new chat or select an existing conversation.")
        return

    session = session_manager.get_session(current_session_id)

    if session is None:
        st.warning("This conversation could not be found.")
        return

    st.subheader(format_session_label(session))

    memory = getattr(chatbot_engine, "conversation_memory", None)

    if memory is None or not callable(
        getattr(memory, "get_history", None)
    ):
        st.error("Chatbot engine does not expose conversation history.")
        return

    history = memory.get_history(current_session_id)

    for message in get_display_history(history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_query = st.chat_input("Ask a question about your documents...")

    if not user_query:
        return

    if not user_query.strip():
        st.warning("Please enter a question.")
        return

    if not history:
        session_manager.rename_session(
            current_session_id,
            get_session_title_from_query(user_query),
        )

    with st.chat_message("user"):
        st.markdown(user_query)

    try:
        with st.chat_message("assistant"):
            with st.spinner(
                "Searching documents and generating an answer..."
            ):
                response = chatbot_engine.chat(
                    query=user_query,
                    session_id=current_session_id,
                )

                if response_validator is not None:
                    validation = response_validator.validate_response(
                        response
                    )

                    if not validation["is_valid"]:
                        st.warning(
                            "Response validation found issues: "
                            + " ".join(validation["issues"])
                        )

                st.markdown(response["answer"])

                citations = format_citations(
                    response.get("citations", [])
                )

                if citations:
                    with st.expander("Sources and citations"):
                        for index, citation in enumerate(citations, 1):
                            st.markdown(f"{index}. {citation}")

                if response.get("chunks_used", 0):
                    st.caption(
                        f"Based on {response['chunks_used']} document chunks."
                    )

        session_manager.update_activity(current_session_id)
        st.rerun()

    except Exception as error:
        st.error(f"Unable to generate a response: {error}")
