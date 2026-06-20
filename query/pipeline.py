import os
from typing import List, Dict, Any, Optional
from strands import Agent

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
        
        # Initialize the configured LLM model for synthesis
        from agents.model_factory import get_llm_model
        self.model = get_llm_model()
        
        self.synthesis_agent = Agent(
            model=self.model,
            system_prompt=(
                "You are the Synthesis Agent for a multi-contract legal analysis RAG system.\n"
                "Your role is to compile and synthesize findings from specialist agents into a final answer.\n"
                "For every finding, you must:\n"
                "1. Provide a direct, clear answer to the user's query.\n"
                "2. Explicitly cite the source file, page number, and character offsets (start -> end) in the format:\n"
                "   `(Source: <filename>, Page: <page_no> (char <start>-><end>))` or similar inline.\n"
                "3. Verbatim quote the cited text to prove grounding.\n"
                "4. If any specialist's claim failed the grounding check, explicitly mention that the claim "
                "was ungrounded/hallucinated and exclude it from the main answer.\n"
                "5. Present comparisons and aggregations using markdown tables or timelines where applicable."
            )
        )

    def _resolve_page_number(
        self,
        char_start: Optional[int],
        char_end: Optional[int],
        parents: List[Dict[str, Any]]
    ) -> Optional[str]:
        """Resolves absolute character offsets to a page range string (e.g. '3' or '2-3') using parent chunks."""
        if char_start is None or char_end is None or not parents:
            return None
        matched_pages = set()
        for p in parents:
            # Check if there is overlap between [char_start, char_end] and the parent chunk's range [p['char_start'], p['char_end']]
            if max(char_start, p['char_start']) <= min(char_end, p['char_end']):
                matched_pages.add(p['page_start'])
                matched_pages.add(p['page_end'])
        if not matched_pages:
            return None
        min_page = min(matched_pages)
        max_page = max(matched_pages)
        if min_page == max_page:
            return str(min_page)
        return f"{min_page}-{max_page}"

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

    async def _analyze_doc_aggregation(self, doc: Dict[str, str], sub_query: str, semaphore: Any) -> Dict[str, Any]:
        """Runs the aggregation agent for a single document under bounded concurrency."""
        async with semaphore:
            doc_id = doc['document_id']
            context_text, parents = self._retrieve_context_for_query(sub_query, document_id=doc_id)
            res = await self.aggregation_agent.analyze_async(sub_query, context_text)
            
            items_checked = []
            doc_context = "\n\n".join(p['raw_text'] for p in parents)
            for item in res.items:
                grounded = True
                g_res_text = ""
                if item.status == "present" and item.citation and doc_context:
                    g_res = await self.grounding_checker.check_claim_async(item.reasoning, item.citation, doc_context)
                    grounded = g_res.entailed
                    g_res_text = g_res.reasoning
                
                page_no = self._resolve_page_number(item.char_start, item.char_end, parents)
                items_checked.append({
                    **item.model_dump(),
                    "grounded": grounded,
                    "grounding_reason": g_res_text,
                    "page_number": page_no
                })
            return {
                "reasoning": res.reasoning,
                "items": items_checked
            }

    async def _analyze_doc_timeline(self, doc: Dict[str, str], sub_query: str, semaphore: Any) -> Dict[str, Any]:
        """Runs the timeline agent for a single document under bounded concurrency."""
        async with semaphore:
            doc_id = doc['document_id']
            context_text, parents = self._retrieve_context_for_query(sub_query, document_id=doc_id)
            res = await self.timeline_agent.analyze_async(sub_query, context_text)
            
            events_checked = []
            doc_context = "\n\n".join(p['raw_text'] for p in parents)
            for event in res.events:
                grounded = True
                g_res_text = ""
                if doc_context:
                    g_res = await self.grounding_checker.check_claim_async(event.obligation, event.citation, doc_context)
                    grounded = g_res.entailed
                    g_res_text = g_res.reasoning
                
                page_no = self._resolve_page_number(event.char_start, event.char_end, parents)
                events_checked.append({
                    **event.model_dump(),
                    "grounded": grounded,
                    "grounding_reason": g_res_text,
                    "page_number": page_no
                })
            return {
                "reasoning": res.reasoning,
                "events": events_checked
            }

    async def execute_query(self, user_query: str) -> str:
        """
        Main pipeline execution entry point (fully asynchronous).
        """
        import asyncio
        print(f"Routing query: {repr(user_query)}")
        plan: ExecutionPlan = await self.router.route_query_async(user_query)
        print(f"Execution Plan: {plan.reasoning}")
        
        all_findings = []
        
        for task in plan.sub_tasks:
            agent_type = task.agent
            sub_query = task.query
            print(f"\nExecuting Sub-task: Agent={agent_type} | Query={sub_query}")
            
            if agent_type == "absence":
                # Absence agent: retrieve candidates globally, run LLM analysis
                context_text, parents = self._retrieve_context_for_query(sub_query)
                res = await self.absence_agent.analyze_async(sub_query, context_text)
                
                # Grounding Check
                grounded = True
                grounding_reason = ""
                doc_parents = []
                if res.present and res.citation:
                    # Match parent by document_id and concatenate its text chunks
                    doc_parents = [p for p in parents if p['document_id'] == res.citation]
                    if not doc_parents and parents:
                        doc_parents = parents
                    doc_context = "\n\n".join(p['raw_text'] for p in doc_parents)
                    
                    if doc_context:
                        g_res = await self.grounding_checker.check_claim_async(res.reasoning, res.citation, doc_context)
                        grounded = g_res.entailed
                        grounding_reason = g_res.reasoning
                
                page_no = self._resolve_page_number(res.char_start, res.char_end, doc_parents or parents)
                result_dict = res.model_dump()
                result_dict["page_number"] = page_no
                all_findings.append({
                    "agent": "absence",
                    "query": sub_query,
                    "result": result_dict,
                    "grounded": grounded,
                    "grounding_reason": grounding_reason
                })
                
            elif agent_type == "comparative":
                # Comparative agent: global search across all docs
                context_text, parents = self._retrieve_context_for_query(sub_query)
                
                # Fallback search safety net
                all_docs = self._get_all_documents()
                seen_docs = {p['document_id'] for p in parents}
                
                additional_context = []
                for doc in all_docs:
                    if doc['document_id'] not in seen_docs:
                        print(f"  Fallback search for document: {doc['source_file']}")
                        fallback_text, fallback_parents = self._retrieve_context_for_query(sub_query, document_id=doc['document_id'])
                        if fallback_text:
                            additional_context.append(fallback_text)
                            parents.extend(fallback_parents)
                
                if additional_context:
                    context_text += "\n\n" + "\n\n".join(additional_context)
                    
                res = await self.comparative_agent.analyze_async(sub_query, context_text)
                
                # Grounding checks for each comparison item
                items_checked = []
                for item in res.comparisons:
                    grounded = True
                    g_res_text = ""
                    # Concatenate raw texts from all retrieved parent chunks for this document
                    doc_parents = [p for p in parents if p['document_id'] == item.document_id]
                    doc_context = "\n\n".join(p['raw_text'] for p in doc_parents)
                    
                    if doc_context and item.citation and item.risk_analysis:
                        g_res = await self.grounding_checker.check_claim_async(item.risk_analysis, item.citation, doc_context)
                        grounded = g_res.entailed
                        g_res_text = g_res.reasoning
                    
                    page_no = self._resolve_page_number(item.char_start, item.char_end, doc_parents)
                    items_checked.append({
                        **item.model_dump(),
                        "grounded": grounded,
                        "grounding_reason": g_res_text,
                        "page_number": page_no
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
                # Aggregation/Timeline: bounded concurrency fan-out per document
                docs = self._get_all_documents()
                print(f"  Fanning out per-document retrieval across {len(docs)} documents with max concurrency = {settings.max_concurrent_llm_calls}...")
                
                semaphore = asyncio.Semaphore(settings.max_concurrent_llm_calls)
                
                if agent_type == "aggregation":
                    tasks = [self._analyze_doc_aggregation(doc, sub_query, semaphore) for doc in docs]
                    doc_findings = await asyncio.gather(*tasks)
                else:
                    tasks = [self._analyze_doc_timeline(doc, sub_query, semaphore) for doc in docs]
                    doc_findings = await asyncio.gather(*tasks)
                        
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
        result = await self.synthesis_agent.invoke_async(synthesis_prompt)
        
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
