from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

llm = ChatOllama(model="lfm2.5-thinking:1.2b", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)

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
