import os
from typing import List, Dict, Any, Optional
from strands import Agent
from strands.models.gemini import GeminiModel
from google.genai import Client

from config.settings import settings
from storage.postgres_client import PostgresClient
from storage.qdrant_client import QdrantClientWrapper
from ingestion.embedding import get_embedder
from agents.router import QueryRouter, ExecutionPlan
from agents.grounding_checker import GroundingChecker
from agents.specialists import (
    AbsenceSpecialist,
    ComparativeSpecialist,
    AggregationSpecialist,
    TimelineSpecialist
)

class QueryPipeline:
    """
    Orchestrates the entire multi-agent RAG query execution pipeline.
    """
    def __init__(self):
        # Initialize router, specialists, grounding checker, and clients
        self.router = QueryRouter()
        self.absence_agent = AbsenceSpecialist()
        self.comparative_agent = ComparativeSpecialist()
        self.aggregation_agent = AggregationSpecialist()
        self.timeline_agent = TimelineSpecialist()
        self.grounding_checker = GroundingChecker()
        
        self.pg_client = PostgresClient()
        self.qdrant_client = QdrantClientWrapper()
        
        # Initialize official GenAI client and Strands Gemini wrapper for synthesis
        client = Client(api_key=settings.gemini_api_key)
        self.model = GeminiModel(client=client, model_id=settings.gemini_model_id)
        
        self.synthesis_agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Synthesis Agent for a multi-contract legal analysis RAG system.\n"
                "Your role is to compile and synthesize findings from specialist agents into a final answer.\n"
                "For every finding, you must:\n"
                "1. Provide a direct, clear answer to the user's query.\n"
                "2. Explicitly cite the source file, page number, and character offsets (start -> end).\n"
                "3. Verbatim quote the cited text to prove grounding.\n"
                "4. If any specialist's claim failed the grounding check, explicitly mention that the claim "
                "was ungrounded/hallucinated and exclude it from the main answer.\n"
                "5. Present comparisons and aggregations using markdown tables or timelines where applicable."
            )
        )

    def _get_all_documents(self) -> List[Dict[str, str]]:
        """Helper to get all documents stored in PostgreSQL."""
        with self.pg_client.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT document_id, source_file FROM documents;")
                rows = cur.fetchall()
                return [{"document_id": r[0], "source_file": r[1]} for r in rows]

    def _retrieve_context_for_query(
        self,
        sub_query: str,
        document_id: Optional[str] = None
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        Embeds the sub_query, performs Qdrant hybrid search, fetches raw parent text
        from Postgres, and returns a formatted context string + raw parent chunks list.
        """
        embedder = get_embedder()
        emb = embedder.embed_query(sub_query)
        
        # Run hybrid retrieval
        hits = self.qdrant_client.hybrid_search(
            dense_query=emb['dense'],
            sparse_query=emb['sparse'],
            top_k=10,
            document_id=document_id
        )
        
        context_parts = []
        retrieved_parents = []
        seen_parents = set()
        
        for hit in hits:
            parent_id = hit['payload']['parent_chunk_id']
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            
            # Fetch raw parent text from PostgreSQL
            parent = self.pg_client.get_parent_chunk(parent_id)
            if parent:
                retrieved_parents.append(parent)
                context_parts.append(
                    f"--- START CHUNK (Doc ID: {parent['document_id']}, File: {parent['source_file']}, "
                    f"Page: {parent['page_start']}-{parent['page_end']}, Offsets: {parent['char_start']}-{parent['char_end']}) ---\n"
                    f"{parent['raw_text']}\n"
                    f"--- END CHUNK ---"
                )
                
        context_text = "\n\n".join(context_parts)
        return context_text, retrieved_parents

    def execute_query(self, user_query: str) -> str:
        """
        Main pipeline execution entry point.
        """
        print(f"Routing query: {repr(user_query)}")
        plan: ExecutionPlan = self.router.route_query(user_query)
        print(f"Execution Plan: {plan.reasoning}")
        
        all_findings = []
        
        for task in plan.sub_tasks:
            agent_type = task.agent
            sub_query = task.query
            print(f"\nExecuting Sub-task: Agent={agent_type} | Query={sub_query}")
            
            if agent_type == "absence":
                # Absence agent: retrieve candidates across all or a specific doc if named
                # For this implementation, we search globally, and let the agent check
                context_text, parents = self._retrieve_context_for_query(sub_query)
                res = self.absence_agent.analyze(sub_query, context_text)
                
                # Grounding Check
                grounded = True
                grounding_reason = ""
                if res.present and res.citation:
                    # Find matching parent
                    matching_parent = next((p for p in parents if p['document_id'] == res.citation), None)
                    # If not found, check any parent
                    if not matching_parent and parents:
                        matching_parent = parents[0]
                    if matching_parent:
                        g_res = self.grounding_checker.check_claim(res.reasoning, res.citation, matching_parent['raw_text'])
                        grounded = g_res.entailed
                        grounding_reason = g_res.reasoning
                
                all_findings.append({
                    "agent": "absence",
                    "query": sub_query,
                    "result": res.model_dump(),
                    "grounded": grounded,
                    "grounding_reason": grounding_reason
                })
                
            elif agent_type == "comparative":
                # Comparative agent: global search across all docs
                context_text, parents = self._retrieve_context_for_query(sub_query)
                
                # Check for zero matches safety net:
                # If some documents have no chunks in the context, run fallback scoped retrieval
                all_docs = self._get_all_documents()
                seen_docs = {p['document_id'] for p in parents}
                
                additional_context = []
                for doc in all_docs:
                    if doc['document_id'] not in seen_docs:
                        print(f"  Fallback search for document: {doc['source_file']}")
                        fallback_text, _ = self._retrieve_context_for_query(sub_query, document_id=doc['document_id'])
                        if fallback_text:
                            additional_context.append(fallback_text)
                
                if additional_context:
                    context_text += "\n\n" + "\n\n".join(additional_context)
                    
                res = self.comparative_agent.analyze(sub_query, context_text)
                
                # Grounding checks for each comparison item
                items_checked = []
                for item in res.comparisons:
                    grounded = True
                    g_res_text = ""
                    # Find parent
                    parent = next((p for p in parents if p['document_id'] == item.document_id), None)
                    if parent:
                        g_res = self.grounding_checker.check_claim(item.risk_analysis, item.citation, parent['raw_text'])
                        grounded = g_res.entailed
                        g_res_text = g_res.reasoning
                    items_checked.append({
                        **item.model_dump(),
                        "grounded": grounded,
                        "grounding_reason": g_res_text
                    })
                    
                all_findings.append({
                    "agent": "comparative",
                    "query": sub_query,
                    "result": {
                        "reasoning": res.reasoning,
                        "comparisons": items_checked
                    }
                })
                
            elif agent_type in ("aggregation", "timeline"):
                # Aggregation/Timeline: mandatory per-document fan-out retrieval
                docs = self._get_all_documents()
                print(f"  Fanning out per-document retrieval across {len(docs)} documents...")
                
                doc_findings = []
                for doc in docs:
                    doc_id = doc['document_id']
                    source_file = doc['source_file']
                    
                    context_text, parents = self._retrieve_context_for_query(sub_query, document_id=doc_id)
                    
                    if agent_type == "aggregation":
                        res = self.aggregation_agent.analyze(sub_query, context_text)
                        # Grounding checks for aggregated items
                        items_checked = []
                        for item in res.items:
                            grounded = True
                            g_res_text = ""
                            if item.status == "present" and item.citation and parents:
                                g_res = self.grounding_checker.check_claim(item.reasoning, item.citation, parents[0]['raw_text'])
                                grounded = g_res.entailed
                                g_res_text = g_res.reasoning
                            items_checked.append({
                                **item.model_dump(),
                                "grounded": grounded,
                                "grounding_reason": g_res_text
                            })
                        doc_findings.append({
                            "reasoning": res.reasoning,
                            "items": items_checked
                        })
                    else:  # timeline
                        res = self.timeline_agent.analyze(sub_query, context_text)
                        # Grounding checks for timeline events
                        events_checked = []
                        for event in res.events:
                            grounded = True
                            g_res_text = ""
                            if parents:
                                g_res = self.grounding_checker.check_claim(event.obligation, event.citation, parents[0]['raw_text'])
                                grounded = g_res.entailed
                                g_res_text = g_res.reasoning
                            events_checked.append({
                                **event.model_dump(),
                                "grounded": grounded,
                                "grounding_reason": g_res_text
                            })
                        doc_findings.append({
                            "reasoning": res.reasoning,
                            "events": events_checked
                        })
                        
                all_findings.append({
                    "agent": agent_type,
                    "query": sub_query,
                    "result": doc_findings
                })

        # Synthesis
        print("\nSynthesizing final response...")
        synthesis_prompt = (
            f"Original Query: {user_query}\n\n"
            f"Execution Plan: {plan.reasoning}\n\n"
            f"Specialist Findings:\n{str(all_findings)}"
        )
        # Use invoke_async and wait for the result
        import asyncio
        result = asyncio.run(self.synthesis_agent.invoke_async(synthesis_prompt))
        
        # Extract text content from result
        final_text = ""
        if result.message:
            msg = result.message
            content = msg.get('content', [])
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and 'text' in block:
                        final_text += block['text']
            
        return final_text
