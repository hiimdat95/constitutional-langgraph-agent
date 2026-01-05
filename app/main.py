from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from .agent import create_graph
import os

load_dotenv()

app = FastAPI(title="Constitutional LangGraph Agent")

class QueryRequest(BaseModel):
    message: str
    max_critiques: int = 3

@app.get("/")
def root():
    return {"message": "Constitutional AI Agent with LangGraph is running!"}

@app.post("/query")
async def query_agent(request: QueryRequest):
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY not set in .env")

    graph = create_graph()

    inputs = {
        "messages": [{"type": "human", "content": request.message}],
        "critique_count": 0,
        "max_critiques": request.max_critiques,
        "critique_feedback": ""
    }

    result = []
    try:
        for chunk in graph.stream(inputs):
            for node, state in chunk.items():
                if "messages" in state:
                    last_msg = state["messages"][-1]
                    if hasattr(last_msg, "content"):
                        result.append({"node": node, "content": last_msg.content})
        return {"response": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))