from dotenv import load_dotenv
load_dotenv()

from crewai import Crew, Task
from langchain_openai import ChatOpenAI
import os

from vectordb.qdrant_store import init_db, search_docs
from agents.research_agent import create_research_agent
from agents.answer_agent import create_answer_agent

init_db()

llm = ChatOpenAI(
    model="llama-3.1-8b-instant",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY")
)


def run_agentic_rag(query: str):
    doc_context = search_docs(query)

    research_agent = create_research_agent(llm)
    answer_agent = create_answer_agent(llm)

    research_task = Task(
        description=f"Research '{query}' using web search if required.",
        agent=research_agent
    )

    answer_task = Task(
        description=(
            f"Use this document context:\n{doc_context}\n\n"
            f"And web research to answer the query accurately."
        ),
        agent=answer_agent,
        context=[research_task]
    )

    crew = Crew(
        agents=[research_agent, answer_agent],
        tasks=[research_task, answer_task],
        verbose=True
    )

    return crew.kickoff()
