from dotenv import load_dotenv
from typing import List
from pydantic import BaseModel, Field

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

class Source(BaseModel):
    """Schema for a source used by the agent."""

    url: str = Field(description="The URL for the source.")

class AgentResponse(BaseModel):
    """Schema for the agent response."""

    answer: str = Field(description="The agent's answer to the query.")
    sources: List[Source] = Field(default_factory=list, description="The list of sources used to generate the answer.")

llm = ChatOllama(model="lfm2.5-thinking:1.2b", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": HumanMessage("What is the weather in Tokyo?")
        }
    )
    print(result)


if __name__ == "__main__":
    main()
