from pydantic import BaseModel, Field
from strands import Agent
from config.settings import settings

class GroundingCheckResult(BaseModel):
    entailed: bool = Field(description="True if the citation fully and accurately supports the claim, False otherwise.")
    reasoning: str = Field(description="Detailed analysis explaining whether the citation supports the claim, highlighting any negation mismatches, contradictions, or missing conditions.")

class GroundingChecker:
    """
    Two-layer Grounding Checker:
      - Layer 1 (Deterministic): Verifies the citation exists as a verbatim substring in the raw parent chunk.
      - Layer 2 (LLM Entailment): Verifies the semantic claim matches the actual contract citation text.
    """
    def __init__(self):
        from agents.model_factory import get_llm_model
        self.model = get_llm_model()
        
        self.agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Grounding Checker Agent.\n"
                "Your role is to determine if a claim made about a contract is fully supported by the verbatim citation.\n"
                "Pay close attention to:\n"
                "1. Negation mismatch: check if the text says someone is NOT liable or obligated, but the claim states they are.\n"
                "2. Qualification mismatch: check if the text has qualifiers (e.g., 'subject to Clause 4', 'unless otherwise agreed') that are ignored in the claim.\n"
                "3. Literal accuracy: verify the citation matches the meaning of the claim."
            ),
            structured_output_model=GroundingCheckResult
        )

    def check_claim(self, claim: str, citation: str, parent_chunk_text: str) -> GroundingCheckResult:
        import re
        
        # Clean citation
        clean_citation = citation.strip()
        
        # Helper to normalize all whitespace and newlines for a robust containment check
        def normalize(t: str) -> str:
            return re.sub(r'\s+', ' ', t).strip()
            
        # Layer 1: Deterministic check (whitespace-insensitive)
        if normalize(clean_citation) not in normalize(parent_chunk_text):
            return GroundingCheckResult(
                entailed=False,
                reasoning=(
                    "Deterministic Check FAILED: The citation is not a verbatim substring of the raw parent chunk. "
                    "This suggests a hallucinated or modified citation."
                )
            )
            
        # Layer 2: LLM Entailment
        prompt = (
            f"Claim: {claim}\n\n"
            f"Verbatim Citation: {clean_citation}\n\n"
            "Evaluate if the citation supports the claim."
        )
        return self.agent.structured_output(GroundingCheckResult, prompt=prompt)

    async def check_claim_async(self, claim: str, citation: str, parent_chunk_text: str) -> GroundingCheckResult:
        import re
        
        clean_citation = citation.strip()
        
        def normalize(t: str) -> str:
            return re.sub(r'\s+', ' ', t).strip()
            
        if normalize(clean_citation) not in normalize(parent_chunk_text):
            return GroundingCheckResult(
                entailed=False,
                reasoning=(
                    "Deterministic Check FAILED: The citation is not a verbatim substring of the raw parent chunk. "
                    "This suggests a hallucinated or modified citation."
                )
            )
            
        prompt = (
            f"Claim: {claim}\n\n"
            f"Verbatim Citation: {clean_citation}\n\n"
            "Evaluate if the citation supports the claim."
        )
        return await self.agent.structured_output_async(GroundingCheckResult, prompt=prompt)
