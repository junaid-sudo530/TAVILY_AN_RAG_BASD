
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware


from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()

app = FastAPI(title="LangChain Tavily Chatbot") 

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    )
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7,
)

tavily_tool = TavilySearch(
    max_results=3,
    topic="general",
    search_depth="basic",
    include_answer=False,
    include_raw_content=False,
)

agent = create_agent(
    model=llm,
    tools=[tavily_tool],
    system_prompt="""You are a helpful assistant with web search (Tavily).
Search only when the question needs current or external information.
Do at most ONE search unless the first result is clearly insufficient.
Answer concisely and include source URLs. Never make up information.""",
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"message": "AI Agent is running"}

@app.post("/chat")
def chat(request: ChatRequest):

    response = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": request.message}
            ]
        }
    )

    return {
        "question": request.message,
        "answer": response["messages"][-1].content
    }
