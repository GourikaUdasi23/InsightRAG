import os
from tavily import TavilyClient
from langchain.tools import Tool

def _web_search_fn(query: str) -> str:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY not found")

    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, max_results=5)

    return "\n\n".join(
        f"{r['title']}\n{r['content']}\n{r['url']}"
        for r in response.get("results", [])
    )

web_search_tool = Tool(
    name="Web Search",
    func=_web_search_fn,
    description="Search the web for up-to-date and factual information"
)
