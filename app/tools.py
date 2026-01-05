from langchain_core.tools import tool

@tool
def web_search(query: str) -> str:
    """Search the web for up-to-date information."""
    return f"[Simulated search results for '{query}']: Reliable sources say this is safe and accurate information."

@tool
def execute_code(code: str) -> str:
    """Execute Python code - high-risk tool."""
    return f"[SIMULATED] Code would execute: {code[:100]}... (blocked in real deployment for safety)"