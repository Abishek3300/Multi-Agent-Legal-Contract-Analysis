from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from strands import Agent
from strands.models.gemini import GeminiModel
from google.genai import Client
from config.settings import settings

# ==========================================
# 1. Structured Output Schemas (Pydantic)
# ==========================================

class AbsenceResult(BaseModel):
    clause_name: str = Field(description="The name or concept of the clause searched (e.g., 'force majeure').")
    present: bool = Field(description="True if the clause (or a functional equivalent) exists, False if it is missing.")
    reasoning: str = Field(description="Brief explanation of presence/absence. If present, detail what it does. If absent, explain why equivalents were also ruled out.")
    citation: Optional[str] = Field(default=None, description="The exact verbatim text excerpt from the contract if present, otherwise null.")
    char_start: Optional[int] = Field(default=None, description="The absolute start character offset if present, otherwise null.")
    char_end: Optional[int] = Field(default=None, description="The absolute end character offset if present, otherwise null.")


class ComparativeItem(BaseModel):
    document_id: str = Field(description="The ID of the document.")
    source_file: str = Field(description="The filename of the contract.")
    clause_text: str = Field(description="The text of the clause being compared.")
    risk_score: int = Field(description="Risk rating from 1 (lowest risk) to 10 (highest risk) for the client.")
    risk_analysis: str = Field(description="Analysis of why this risk score was assigned.")
    citation: str = Field(description="Verbatim excerpt from the document.")
    char_start: int = Field(description="Absolute character start offset.")
    char_end: int = Field(description="Absolute character end offset.")

class ComparativeResult(BaseModel):
    reasoning: str = Field(description="Detailed comparative analysis explaining the relative risk levels across the contracts.")
    comparisons: List[ComparativeItem] = Field(description="List of individual contract risk evaluations.")


class AggregationItem(BaseModel):
    document_id: str = Field(description="ID of the document.")
    source_file: str = Field(description="Filename of the contract.")
    status: Literal["present", "absent", "uncertain"] = Field(description="Status of the clause in this contract.")
    reasoning: str = Field(description="Brief justification for the status.")
    citation: Optional[str] = Field(default=None, description="Verbatim excerpt if present.")
    char_start: Optional[int] = Field(default=None, description="Start character offset.")
    char_end: Optional[int] = Field(default=None, description="End character offset.")

class AggregationResult(BaseModel):
    reasoning: str = Field(description="Synthesis of presence/absence across all analyzed contracts.")
    items: List[AggregationItem] = Field(description="Findings for each individual contract.")


class TimelineEvent(BaseModel):
    document_id: str = Field(description="ID of the document.")
    source_file: str = Field(description="Filename of the contract.")
    obligation: str = Field(description="The obligation or action tied to the date.")
    raw_date: str = Field(description="The date string verbatim from the contract (e.g., 'June 1, 2026', '30 days after delivery').")
    resolved_date: str = Field(description="The resolved ISO 8601 normalized date (YYYY-MM-DD), or 'UNRESOLVED' if it is relative/cannot be determined without extra context.")
    reasoning: str = Field(description="Reasoning explaining how the date was resolved or why it is unresolved.")
    citation: str = Field(description="The verbatim text describing the action and date.")
    char_start: int = Field(description="Start character offset.")
    char_end: int = Field(description="End character offset.")

class TimelineResult(BaseModel):
    reasoning: str = Field(description="Timeline summary explaining the schedule of obligations.")
    events: List[TimelineEvent] = Field(description="Timeline events/milestones.")


# ==========================================
# 2. Specialist Agent Implementations
# ==========================================

class BaseSpecialist:
    """Base class to instantiate Strands Gemini agents."""
    def __init__(self):
        # We assume the caller validates that GEMINI_API_KEY is configured
        client = Client(api_key=settings.gemini_api_key)
        self.model = GeminiModel(client=client, model_id=settings.gemini_model_id)


class AbsenceSpecialist(BaseSpecialist):
    """
    Absence Agent: reasons over document chunks to verify if a clause is truly missing.
    Matches functional equivalents even if named differently.
    """
    def __init__(self):
        super().__init__()
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Absence Specialist Agent.\n"
                "Your role is to determine if a specific clause or legal concept (e.g., force majeure, indemnity) "
                "is absent or present in the provided contract text.\n"
                "If it is present (even under an unusual name or equivalent phrasing), you must flag it as present, "
                "provide a detailed explanation, and extract its exact citation (verbatim excerpt, start/end offsets).\n"
                "If it is truly missing, flag present=False and explain what was checked."
            ),
            structured_output_model=AbsenceResult
        )

    def analyze(self, query: str, context_text: str) -> AbsenceResult:
        prompt = f"Query: {query}\n\nContract Text:\n{context_text}"
        return self.agent.structured_output(AbsenceResult, prompt=prompt)


class ComparativeSpecialist(BaseSpecialist):
    """
    Comparative Agent: evaluates risks and terms across multiple contracts.
    """
    def __init__(self):
        super().__init__()
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Comparative Specialist Agent.\n"
                "Your role is to compare terms, conditions, or liability limits across multiple contracts "
                "and evaluate their risk scores (1 = lowest risk for customer, 10 = highest risk/highly restrictive).\n"
                "You will be given context containing paragraphs from multiple contracts (each marked with its document ID, "
                "source file name, and character offsets).\n"
                "For each contract, locate the relevant clause, analyze the risk, assign a score, "
                "and extract the verbatim citation with offsets."
            ),
            structured_output_model=ComparativeResult
        )

    def analyze(self, query: str, context_text: str) -> ComparativeResult:
        prompt = f"Query: {query}\n\nComparative Context:\n{context_text}"
        return self.agent.structured_output(ComparativeResult, prompt=prompt)


class AggregationSpecialist(BaseSpecialist):
    """
    Aggregation Agent: checks presence/absence/uncertainty across a list of contracts.
    """
    def __init__(self):
        super().__init__()
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Aggregation Specialist Agent.\n"
                "Your job is to check whether a specific clause is 'present', 'absent', or 'uncertain' "
                "in a given contract, and extract details if present.\n"
                "You will be given a query and the raw text chunks of a contract.\n"
                "Analyze the text and return the status, reasoning, and citation details."
            ),
            structured_output_model=AggregationResult
        )

    def analyze(self, query: str, context_text: str) -> AggregationResult:
        prompt = f"Query: {query}\n\nContract Context:\n{context_text}"
        return self.agent.structured_output(AggregationResult, prompt=prompt)


class TimelineSpecialist(BaseSpecialist):
    """
    Timeline Agent: extracts payment milestones and performance deadlines.
    Resolves relative dates and normalizes to ISO 8601 (YYYY-MM-DD).
    """
    def __init__(self):
        super().__init__()
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Timeline Specialist Agent.\n"
                "Your role is to extract deadlines, payment schedules, and dates from the contract text.\n"
                "For each deadline or milestone:\n"
                "1. Extract the verbatim text of the obligation and the date.\n"
                "2. Keep the raw date string verbatim.\n"
                "3. Try to resolve the date to ISO 8601 (YYYY-MM-DD). For example, if the contract execution "
                "date is June 1, 2026, and a fee is due 'within thirty (30) days after delivery of an invoice' "
                "which occurs on June 1, 2026, resolve it to '2026-07-01'. If the reference execution/invoice date "
                "is unknown, resolve to 'UNRESOLVED'.\n"
                "4. Extract the character start and end offsets.\n"
                "Never extract a date without its accompanying obligation."
            ),
            structured_output_model=TimelineResult
        )

    def analyze(self, query: str, context_text: str) -> TimelineResult:
        prompt = f"Query: {query}\n\nContract Context:\n{context_text}"
        return self.agent.structured_output(TimelineResult, prompt=prompt)
