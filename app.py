"""The chat page. Start it with: streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="Ask HR", page_icon="💬")


@st.cache_resource(show_spinner="Loading the policy search...")
def load_agent():
    """Import the agent once. The import is slow because it loads the embedding model."""
    from agent import run_agent
    return run_agent


def show_reply(reply):
    """Show an answer, the sources it cites and the steps the agent took."""
    st.markdown(reply["answer"])
    st.caption("Sources: " + (", ".join(reply["sources"]) or "none"))
    with st.expander(f"Agent steps ({len(reply['steps'])})"):
        for number, step in enumerate(reply["steps"], start=1):
            st.markdown(f"**{number}. `{step['tool']}`**")
            st.write("Called with:", step["arguments"])
            result = step["result"]
            if step["tool"] == "search_policy" and isinstance(result, list):
                st.write(f"Sections found: {len(result)}")
                for chunk in result:
                    st.markdown(f"- **{chunk['section']}** ({chunk['source']}, score {chunk['score']})")
                    st.caption(chunk["text"])
            else:
                st.write("Returned:", result)


st.title("Ask HR")
st.caption("Nimbus Tech policy assistant. Each question is answered on its own, so include all the details.")

state = st.session_state
state.setdefault("name", "")
state.setdefault("history", [])  # finished (question, reply) pairs, for display only
state.setdefault("pending", None)  # the question being answered now

# Ask for the name once. It stays until the page is refreshed.
if not state.name:
    with st.form("name_form"):
        name = st.text_input("What is your name?").strip()
        if st.form_submit_button("Start") and name:
            state.name = name
            st.rerun()
    st.stop()

try:
    run_agent = load_agent()
except Exception as error:
    st.error(f"Couldn't load the agent. Have you run `python ingest.py`?\n\n{type(error).__name__}: {error}")
    st.stop()

st.chat_message("assistant").write(f"Hi {state.name}, ask me about leave, work from home, expenses, conduct or IT.")

for question, reply in state.history:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        show_reply(reply)

# The box is locked while the agent works, because a new message would cancel the running answer.
question = st.chat_input("Ask a question", disabled=state.pending is not None)
if question:
    state.pending = question
    st.rerun()

if state.pending:
    st.chat_message("user").write(state.pending)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Checking the policies. This can take a few minutes...", show_time=True):
                reply = run_agent(state.pending, state.name)
        except Exception as error:
            reply = {
                "answer": f"Something went wrong. Is Ollama running?\n\n{type(error).__name__}: {error}",
                "sources": [],
                "steps": [],
            }
    state.history.append((state.pending, reply))
    state.pending = None
    st.rerun()
