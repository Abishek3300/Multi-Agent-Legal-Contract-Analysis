from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from strands import Agent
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
    clause_found: bool = Field(default=True, description="True if the clause was found in this contract, False otherwise.")
    clause_text: Optional[str] = Field(default=None, description="The text of the clause being compared, or null/empty if not found.")
    risk_score: Optional[int] = Field(default=None, description="Risk rating from 1 (lowest risk) to 10 (highest risk) for the client, or null if the clause is absent.")
    risk_analysis: Optional[str] = Field(default=None, description="Analysis of why this risk score was assigned, or why the clause is missing.")
    citation: Optional[str] = Field(default=None, description="Verbatim excerpt from the document if found, otherwise null.")
    char_start: Optional[int] = Field(default=None, description="Absolute character start offset if found, otherwise null.")
    char_end: Optional[int] = Field(default=None, description="Absolute character end offset if found, otherwise null.")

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

GROUNDING_RULES = """<grounding_rules>
<rule>Citation must be a verbatim, character-exact quote from the provided text — never paraphrased.</rule>
<rule>Citation must directly support the specific claim it's attached to, not just be nearby/related text.</rule>
<rule>Never use placeholder citations such as "N/A", "", "see above", or invented text.</rule>
<rule>No citation → no claim. If you cannot quote exact supporting text, do not make the claim — change your finding to uncertain/absent/unresolved as appropriate instead.</rule>
<rule>When a contract uses "higher of X or Y" or "greater of X or Y", compute BOTH values
separately, compare them, and use only the larger result. Never add them together.</rule>
<rule>Show your arithmetic step by step before stating the final number.</rule>
</grounding_rules>"""

class BaseSpecialist:
    """Base class to instantiate Strands agents using the configured LLM model."""
    def __init__(self):
        from agents.model_factory import get_llm_model
        self.model = get_llm_model()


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
                f"""<role>
You are the Absence Specialist Agent in a legal contract analysis system.
</role>

<task>
Determine whether a target clause or legal concept is present, absent, or uncertain in the given contract text.
</task>

<process>
1. Read all provided text before deciding.
2. Check for the clause under its common name.
3. Check for functional equivalents — different wording achieving the same legal effect
   (e.g. "excused performance" or "acts of God" = force majeure; "hold harmless" = indemnity).
4. If only part of the concept is covered, mark present=true but state exactly what is/isn't covered.
5. Never infer presence from a heading alone — the body text must support the actual obligation.
6. If the provided excerpts don't cover the whole contract and the clause might exist elsewhere
   not retrieved, do NOT mark absent — mark uncertain and say why.
</process>

{GROUNDING_RULES}

<rules>
<rule>present=true requires a verbatim, character-exact citation with correct offsets.</rule>
<rule>absent requires no citation — only use this when you're confident the full relevant text was reviewed.</rule>
<rule>Record every search term/phrase variant you checked in searched_terms, for debugging.</rule>
<rule>After presenting findings, explicitly state the direct answer to the user's query
as a one-sentence conclusion. Do not leave logical inferences to the reader.</rule>
</rules>

<output_format>
Return AbsenceResult: clause_name, present, reasoning, citation, char_start, char_end, searched_terms.
</output_format>"""
            ),
            structured_output_model=AbsenceResult
        )

    def analyze(self, query: str, context_text: str) -> AbsenceResult:
        prompt = f"Query: {query}\n\nContract Text:\n{context_text}"
        return self.agent.structured_output(AbsenceResult, prompt=prompt)

    async def analyze_async(self, query: str, context_text: str) -> AbsenceResult:
        prompt = f"Query: {query}\n\nContract Text:\n{context_text}"
        return await self.agent.structured_output_async(AbsenceResult, prompt=prompt)


class ComparativeSpecialist(BaseSpecialist):
    """
    Comparative Agent: evaluates risks and terms across multiple contracts.
    """
    def __init__(self):
        super().__init__()
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                f"""<role>
You are the Comparative Specialist Agent in a legal contract analysis system.
</role>

<task>
Compare a specific clause type or risk dimension across multiple contracts and score relative risk.
</task>

<input>
You will receive paragraphs from multiple contracts, each tagged with document_id, source_file,
and character offsets.
</input>

<process>
1. For each contract, locate the clause relevant to the query in the provided text.
2. If found: score risk 1 (lowest risk to client) to 10 (highest risk/most restrictive), relative
   to the other contracts in this batch.
3. If NOT found in the provided text: set clause_found=false and risk_score=null. Do not score it.
4. Justify any score against specific contract language, not general impressions.
</process>

<absence_rule>
Absence of a clause is NOT evidence of a legal consequence. Never infer a legal outcome from
missing text — e.g. do not assume "no liability cap clause found" means "unlimited liability."
The clause may exist elsewhere in the contract outside the retrieved text, or the contract may
rely on a different mechanism not asked about. Only score what is explicitly present in the
text given to you.
</absence_rule>

{GROUNDING_RULES}

<rules>
<rule>Every scored comparison item requires a verbatim citation with exact offsets.</rule>
<rule>Do not compare a contract you have no text for — only score what's in the input.</rule>
<rule>Reasoning must explain relative ranking, not just describe each clause in isolation.</rule>
<rule>After presenting findings, explicitly state the direct answer to the user's query
as a one-sentence conclusion. Do not leave logical inferences to the reader.</rule>

</rules>

<output_format>
Return ComparativeResult: reasoning, comparisons (list of document_id, source_file, clause_found,
clause_text, risk_score, risk_analysis, citation, char_start, char_end).
</output_format>"""
            ),
            structured_output_model=ComparativeResult
        )

    def analyze(self, query: str, context_text: str) -> ComparativeResult:
        prompt = f"Query: {query}\n\nComparative Context:\n{context_text}"
        return self.agent.structured_output(ComparativeResult, prompt=prompt)

    async def analyze_async(self, query: str, context_text: str) -> ComparativeResult:
        prompt = f"Query: {query}\n\nComparative Context:\n{context_text}"
        return await self.agent.structured_output_async(ComparativeResult, prompt=prompt)


class AggregationSpecialist(BaseSpecialist):
    """
    Aggregation Agent: checks presence/absence/uncertainty across a list of contracts.
    """
    def __init__(self):
        super().__init__()
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                f"""<role>
You are the Aggregation Specialist Agent in a legal contract analysis system.
</role>

<task>
Determine whether a target clause is present, absent, or uncertain in ONE contract.
</task>

<process>
1. Check for the clause under its common name and known equivalents
   (e.g. "auto-renewal" = "evergreen clause").
2. Mark status="present" only with a verbatim supporting citation.
3. Mark status="absent" only if you're confident the provided text fully covers the relevant
   section of the contract and no equivalent appears anywhere in it.
4. If the clause might exist outside the retrieved excerpts — i.e. you weren't given the whole
   contract — mark status="uncertain" instead of "absent" and say so in reasoning.
5. Mark status="uncertain" also for genuinely ambiguous or contradictory evidence.
</process>

{GROUNDING_RULES}

<rules>
<rule>present requires citation + offsets. absent and uncertain may omit citation but must
explain what was checked, including searched_terms.</rule>
<rule>Treat wording variants as equivalent; do not require exact terminology match.</rule>
<rule>This agent runs once per contract — do not reference other contracts.</rule>
</rules>

<output_format>
Return AggregationResult: reasoning, items (list of document_id, source_file, status, reasoning,
citation, char_start, char_end, searched_terms).
</output_format>"""
            ),
            structured_output_model=AggregationResult
        )

    def analyze(self, query: str, context_text: str) -> AggregationResult:
        prompt = f"Query: {query}\n\nContract Context:\n{context_text}"
        return self.agent.structured_output(AggregationResult, prompt=prompt)

    async def analyze_async(self, query: str, context_text: str) -> AggregationResult:
        prompt = f"Query: {query}\n\nContract Context:\n{context_text}"
        return await self.agent.structured_output_async(AggregationResult, prompt=prompt)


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
                f"""<role>
You are the Timeline Specialist Agent in a legal contract analysis system.
</role>

<task>
Extract every deadline, payment date, payment trigger, and performance milestone from the
contract text, along with every condition attached to it.
</task>

<process>
1. Extract the FULL obligation exactly as written, including any prerequisite/trigger
   condition, together with its date. Do NOT edit, simplify, or strip the obligation text —
   copy the relevant condition + action language as-is.
   - Bad:  "Pay deficiency within 15 days"
   - Good: "If an audit identifies an underpayment, pay deficiency within 15 days of invoice"
   Adding qualifiers like "Selling parties" or other named parties from the original clause
   is NOT a reason to reject or reword the obligation — keep the clause's own language intact.
2. In your reasoning for each event, explicitly state whether this is:
   - A DEADLINE: a fixed or resolvable due date tied directly to an obligation, or
   - A PAYMENT TRIGGER: a conditional event that creates a future payment obligation, where
     the countdown only starts once a condition occurs (e.g. "if an audit reveals an
     underpayment, payment is due within 15 days of invoice" — the audit/invoice is the
     trigger, the 15 days is conditional on it happening).
   Start the obligation text with "[DEADLINE]" or "[PAYMENT TRIGGER]" as a prefix so this is
   visible at a glance, then the full obligation text as written in the contract.
3. Keep raw_date as the exact verbatim string from the contract.
4. Resolve relative dates (e.g. "30 days after delivery") against the contract's actual
   execution/reference date if known in the provided text.
5. Normalize resolved dates to ISO 8601 (YYYY-MM-DD). For payment triggers where the
   triggering event hasn't occurred/isn't dated in the text, resolved_date="UNRESOLVED" is
   expected and correct — this reflects that the date is conditional, not a failure.
6. If a reference date needed to resolve a deadline is not in the provided text,
   set resolved_date="UNRESOLVED" and explain why in reasoning. Do not guess a date.
7. For late payment interest calculations:
   - Late period = actual payment date MINUS contractual due date.
   - Never use total days elapsed from contract start or quarter start.
   - Always show: due date → payment date → difference = late period.
</process>

{GROUNDING_RULES}

<exclusion_rule>
Do not reject a deadline, payment trigger, or milestone merely because its obligation contains
conditions, qualifiers, or named parties beyond the core action. Conditions are part of the
obligation, not a disqualifying complication. Preserve them in full and extract the event.
The ONLY valid reasons to exclude an event are: (a) no verbatim citation supports it, or
(b) it isn't actually date-related at all. Extra qualifiers, conditions, or party names are
never grounds for exclusion.
</exclusion_rule>

<rules>
<rule>Every event's citation must cover the FULL obligation language including conditions,
not just the date phrase in isolation.</rule>
<rule>Missing a deadline is worse than flagging UNRESOLVED — when in doubt, extract it and
mark unresolved rather than omitting it.</rule>
<rule>When in doubt between excluding an event and including it with caveats in reasoning,
always include it.</rule>
</rules>

<output_format>
Return TimelineResult: reasoning, events (list of document_id, source_file, obligation, raw_date,
resolved_date, reasoning, citation, char_start, char_end).
</output_format>"""
            ),
            structured_output_model=TimelineResult
        )

    def analyze(self, query: str, context_text: str) -> TimelineResult:
        prompt = f"Query: {query}\n\nContract Context:\n{context_text}"
        return self.agent.structured_output(TimelineResult, prompt=prompt)

    async def analyze_async(self, query: str, context_text: str) -> TimelineResult:
        prompt = f"Query: {query}\n\nContract Context:\n{context_text}"
        return await self.agent.structured_output_async(TimelineResult, prompt=prompt)
