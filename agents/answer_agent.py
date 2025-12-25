from crewai import Agent

def create_answer_agent(llm):
    return Agent(
        role="Answer Agent",
        goal="Generate clear, accurate answers using document and web context",
        backstory=(
            "You are a knowledgeable AI assistant who explains concepts "
            "clearly and concisely using the provided context. "
            "You avoid hallucinations and rely only on retrieved information."
        ),
        llm=llm,
        verbose=True
    )
