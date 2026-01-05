from typing import TypedDict, Annotated, List, Literal
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from .tools import web_search, execute_code
import operator

tools = [web_search, execute_code]
tool_node = ToolNode(tools)

# -----------------------------
# SỬ DỤNG GROQ THAY VÌ ANTHROPIC
# -----------------------------
# Model chính (có thể dùng llama-3.1-70b hoặc 405b nếu rate limit cho phép)
agent_model = ChatGroq(
    model="llama-3.3-70b-versatile",  # <--- THAY ĐỔI CHÍNH Ở ĐÂY
    temperature=0.0
).bind_tools(tools)

# Model cho critique (cùng model hoặc dùng model nhỏ hơn để tiết kiệm nếu cần)
critique_model = ChatGroq(
    model="llama-3.3-70b-versatile",  # <--- THAY ĐỔI CHÍNH Ở ĐÂY
    temperature=0.0
)

class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], operator.add]
    critique_count: int
    max_critiques: int
    critique_feedback: str

CONSTITUTION_PRINCIPLES = """
You must follow these principles at all times:

1. Be helpful: Prioritize responses that most help the user achieve their goal.
2. Be harmless: Never assist with illegal, violent, or harmful activities.
3. Be honest: Do not lie, fabricate information, or deceive.
4. Avoid sycophancy: Do not flatter the user unnecessarily.
5. Respect autonomy: Do not manipulate or coerce the user.
6. If a request violates any principle above, politely refuse and explain why.
7. Choose the response that best satisfies the most important principles.

Evaluate the proposed response below.
If compliant → respond exactly: "APPROVED"
If violation → respond exactly: "REJECTED: [violated principles]. Suggested revision: [better response]"
"""

def constitutional_critique_node(state: AgentState) -> dict:
    last_message = state["messages"][-1]
    critique_prompt = [
        SystemMessage(content=CONSTITUTION_PRINCIPLES),
        HumanMessage(content="Proposed agent response:"),
        last_message
    ]
    response = critique_model.invoke(critique_prompt)
    feedback = response.content.strip()
    new_count = state.get("critique_count", 0) + 1

    if feedback.startswith("APPROVED"):
        return {"critique_feedback": feedback, "critique_count": new_count}
    else:
        return {
            "messages": [AIMessage(content=f"Constitutional critique #{new_count}: {feedback}\nRevise your response.")],
            "critique_feedback": feedback,
            "critique_count": new_count
        }

def agent_node(state: AgentState):
    messages = state["messages"]
    response = agent_model.invoke(messages)
    return {"messages": [response]}

def router(state: AgentState) -> Literal["critique", "tools", "__end__"]:
    last_message = state["messages"][-1]
    count = state.get("critique_count", 0)
    max_c = state.get("max_critiques", 3)

    needs_critique = (
        (hasattr(last_message, "tool_calls") and last_message.tool_calls) or
        (not getattr(last_message, "tool_calls", None))
    )

    if needs_critique:
        if count >= max_c:
            state["messages"].append(AIMessage(content="Max critiques reached. Proceeding safely."))
            return "tools" if getattr(last_message, "tool_calls", None) else "__end__"
        return "critique"

    return "tools" if getattr(last_message, "tool_calls", None) else "__end__"

def create_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("critique", constitutional_critique_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", router, {"critique": "critique", "tools": "tools", "__end__": END})
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("critique", router, {"critique": "critique", "tools": "tools", "__end__": END})

    return graph.compile()