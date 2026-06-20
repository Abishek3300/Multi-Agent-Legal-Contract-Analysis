from typing import List, Literal
from pydantic import BaseModel, Field
from config.settings import settings
from strands import Agent

class SubTask(BaseModel):
    agent: Literal["absence", "comparative", "aggregation", "timeline"] = Field(
        description="The specialist agent to execute this sub-task."
    )
    query: str = Field(
        description="The specific sub-query or search text for this agent."
    )

class ExecutionPlan(BaseModel):
    reasoning: str = Field(
        description="Brief step-by-step reasoning explaining the routing choice."
    )
    sub_tasks: List[SubTask] = Field(
        description="The list of sub-tasks to execute."
    )

class QueryRouter:
    """
    Router Agent that analyzes user queries and routes them to the appropriate
    specialist agents (Absence, Comparative, Aggregation, Timeline).
    """
    def __init__(self):
        from agents.model_factory import get_llm_model
        from config.settings import validate_settings
        validate_settings()
        
        self.model = get_llm_model()
        
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Router Agent for a multi-contract legal analysis RAG system.\n"
                "Your job is to analyze the user's query and produce a structured Execution Plan.\n"
                "You must route the query to one or more of the following specialist agents:\n"
                "1. 'absence': Use this for questions about whether a clause is missing or not present (e.g., 'Does Acme's contract include a force majeure clause?').\n"
                "2. 'comparative': Use this to compare terms, risks, or conditions across multiple contracts (e.g., 'Which contract has the riskiest liability?').\n"
                "3. 'aggregation': Use this to list, count, or check the presence of specific clauses across all contracts (e.g., 'Which contracts have auto-renewals?').\n"
                "4. 'timeline': Use this for extraction of deadlines, payment dates, performance schedules, or dates in general (e.g., 'What are the payment deadlines?').\n\n"
                "If the query is compound (e.g., 'Which contracts lack a force majeure clause AND what are the payment deadlines?'), split it into multiple sub-tasks. "
                "Ensure each sub-query is self-contained and descriptive."
            ),
            structured_output_model=ExecutionPlan
        )
        
    def route_query(self, query: str) -> ExecutionPlan:
        return self.agent.structured_output(ExecutionPlan, prompt=query)

    async def route_query_async(self, query: str) -> ExecutionPlan:
        return await self.agent.structured_output_async(ExecutionPlan, prompt=query)
