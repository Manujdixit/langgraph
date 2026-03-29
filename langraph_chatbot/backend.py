from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
chat_model=ChatNVIDIA(model="openai/gpt-oss-120b")

def chat_node(state:ChatState):
    messages=state['messages']
    response=chat_model.invoke(messages)
    return {'messages':[response]}

checkpointer=MemorySaver()

graph = StateGraph(ChatState)

graph.add_node('chat_node',chat_node)

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node',END)

app=graph.compile(checkpointer=checkpointer)
