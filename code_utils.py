import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, END
from typing import TypedDict,List, Optional

def get_secret():
    OPENAI_API_KEY = os.environ['OPENAI_API_KEY']
    return OPENAI_API_KEY

OPENAI_API_KEY = get_secret()
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

from openai import OpenAI
openai_client = OpenAI()

def create_graph():

    class AgentState(TypedDict, total=False):
        query: Optional[str]
        response: Optional[str]
        chat_history_state: Optional[List]
        intent: Optional[str]

    def query_rewriter(state: AgentState) -> AgentState:
        query = state['query']
        chat_history_state = state["chat_history_state"]

        system_msg = """
You are a query rewriter. Your task is to reformulate the user's query using:
1. The current query text.
2. The previous chat history.

RULE: if the intent or current chat conversation doesn't match, do not rewrite the query

Note: maintain context between chat to provide the user with more accurate reults.
"""

        user_msg = f"""Query:{query}
        Chat History: {chat_history_state}"""

        messages = [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ]

        completion = openai_client.responses.create(
            model="gpt-5-nano",
            input=messages,
            reasoning={ "effort": "medium" }
        )
        print("Model reasoning:",completion)
        rewritten_query = completion.output_text
        print("Rewritten query:",rewritten_query)
        state['query'] = rewritten_query
        return state

    def router_node(state: AgentState) -> AgentState:
        query = state["query"]

        system_prompt = """
        You are an intent classifier. Choose exactly one intent:
        - summarize
        - simplify
        - translate
        - unknown

        Rules:
        - If user asks to shorten / brief → summarize
        - If user asks to make easier / simpler → simplify
        - If user asks to convert into another language → translate
        - If the user intent is not clarified -> unknown

        Respond ONLY with the intent keyword.
        """

        res = openai_client.responses.create(
            model="gpt-4o-mini",
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ]
        )

        state["intent"] = res.output_text.strip()
        print("User intent:",res.output_text.strip())
        return state

    def summarize_node(state: AgentState) -> AgentState:
        query = state["query"]

        messages = [
            {"role": "system", "content": "Summarize the text in 2-3 lines."},
            {"role": "user", "content": query}
        ]

        res = openai_client.responses.create(
            model="gpt-4o-mini",
            input=messages
        )
        print("Summarize response:",res.output_text)
        state["response"] = AIMessage(content=res.output_text)
        return state

    def simplify_node(state: AgentState) -> AgentState:
        query = state["query"]

        messages = [
            {"role": "system", "content": "Rewrite the text in very simple language."},
            {"role": "user", "content": query}
        ]

        res = openai_client.responses.create(
            model="gpt-4o-mini",
            input=messages
        )
        print("Simplify response:",res.output_text)
        state["response"] = AIMessage(content=res.output_text)
        return state

    def translate_node(state: AgentState) -> AgentState:
        query = state["query"]

        messages = [
            {"role": "system", "content": "Translate the text to the language requested by the user."},
            {"role": "user", "content": query}
        ]

        res = openai_client.responses.create(
            model="gpt-4o-mini",
            input=messages
        )
        print("Translate response:",res.output_text)
        state["response"] = AIMessage(content=res.output_text)
        return state

    def unknown_node(state: AgentState) -> AgentState:
        state["response"] = AIMessage(content="Please clarify your intent")
        return state

    # ------------------ GRAPH BUILDING ------------------
    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("query_rewriter", query_rewriter)
    graph_builder.add_node("router", router_node)
    graph_builder.add_node("summarize", summarize_node)
    graph_builder.add_node("simplify", simplify_node)
    graph_builder.add_node("translate", translate_node)
    graph_builder.add_node("unknown", unknown_node)

    graph_builder.set_entry_point("query_rewriter")
    graph_builder.add_edge("query_rewriter", "router")

    graph_builder.add_conditional_edges("router", lambda state: state["intent"], {
        "summarize": "summarize",
        "simplify":"simplify",
        "translate":"translate",
        "unknown":"unknown"
    })

    graph_builder.add_edge("summarize", END)
    graph_builder.add_edge("simplify", END)
    graph_builder.add_edge("translate", END)

    graph = graph_builder.compile()

    # image = graph.get_graph().draw_mermaid_png()
    # with open("workflow.png", "wb") as f:
    #     f.write(image)

    return graph