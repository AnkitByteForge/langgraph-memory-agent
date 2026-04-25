from code_utils import create_graph
from chat_history import *

def agent(thread_id,query):
    """ Handles incoming chat requests and invokes the LangGraph-based AI agent.

        Steps:
        1. Initialize (or create) session ID for tracking.
        2. Retrieve previous chat history from mongodb (if any).
        3. Prepare agent state and config.
        4. Invoke the agent via `create_graph()` and `ainvoke()`.
        5. Store chat messages into mongodb.
        6. Return the final agent response.

        Args:
            request (ChatStructure): Input containing `thread_id` and `query`.

        Returns:
            dict: JSON response containing the AI agent's latest message."""
    try:
        # Create LangGraph agent instance
        agent = create_graph()
        # Use provided thread_id or generate new one
        try:
            chat_history = get_chat_history(thread_id)
            chat_msgs = history_to_lc_messages(chat_history)
        except:
            # Default to empty history on error
            chat_msgs = []

        print(chat_msgs)
        # Prepare runtime state object for agent invocation
        state = {
            "query": query,
            "thread_id":thread_id,
            "chat_history_state": chat_msgs,
        }

        # Invoke the LangGraph agent with state and config
        result = agent.invoke(state)

        insert_chat_history(thread_id, query, result["query"], result["response"].content)
        # Return only the AI's latest message as response
        return {"response": result["response"].content}

    except Exception as e:
        # Convert unexpected errors into structured HTTP response
        return {"response": f"Failed to fetch data. {e}"} 