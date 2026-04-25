from pymongo import MongoClient
import uuid
from datetime import datetime
from typing import List, Dict, Optional
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

DB_NAME = "agent_with_memory_demo"
COLLECTION_NAME = "chat_history"

client = MongoClient("mongodb://localhost:27017/")
db = client[DB_NAME]
chat_collection = db[COLLECTION_NAME]

# === Session Utilities ===
def get_or_create_session_id(session_id: Optional[str]) -> str:
    """Return the provided session_id or generate a new one."""
    return session_id or str(uuid.uuid4())

# === State Management ===
def get_last_state(session_id):
    """Fetch most recent record for a session."""
    return chat_collection.find_one(
        {"session_id": session_id},
        sort=[("created_at", -1)]
    )

def insert_chat_history(session_id, user_query,rewritten_query, gpt_response, **kwargs):
    """Insert chat record with inherited state."""
    last_state = get_last_state(session_id) or {}

    # inherit previous state values
    new_state = {**last_state, **kwargs}
    new_state.update({
        "session_id": session_id,
        "user_query": str(user_query),
        "rewritten_query": str(rewritten_query),
        "gpt_response": gpt_response,
        "created_at": datetime.utcnow()
    })

    new_state.pop("_id", None)

    chat_collection.insert_one(new_state)

def get_chat_history(session_id):
    """Fetch all messages for a session in conversational format."""
    cursor = chat_collection.find({"session_id": session_id}).sort("created_at", -1)
    rows = list(cursor)

    messages = []

    for row in rows:
        messages.extend([
            {"role": "human", "content": row.get("user_query", "")},
            {"role": "ai", "content": row.get("gpt_response", "")}
        ])

    return {
        "messages": messages
    }

# === LangChain Helpers ===
def history_to_lc_messages(history):
    """Convert chat history from DB to LangChain message objects."""
    history = history['messages']
    messages = []
    for i in range(0, 10, 2):
        if i < len(history):
            messages.append(HumanMessage(content=history[i]["content"]))
        if i + 1 < len(history):
            messages.append(AIMessage(content=history[i + 1]["content"]))
    return messages

def append_message(history: List[BaseMessage], message: BaseMessage) -> List[BaseMessage]:
    """Return a new list with the message appended."""
    return history + [message]