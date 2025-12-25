from crewai import Agent
from tools.web_search import web_search_tool

def create_research_agent(llm):
    return Agent(
        role="Research Agent",
        goal="Find accurate and up-to-date information using web search",
        backstory=(
            "You are an expert research analyst who knows when and how "
            "to search the web for reliable information."
        ),
        tools=[web_search_tool],
        llm=llm,
        verbose=True
    )
