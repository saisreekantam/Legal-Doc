# agents/orchestrator.py — LangGraph Orchestrator
#
# Builds and compiles the full 7-agent MALDCA pipeline.
# Agents not yet built are present as clearly-marked stubs.
#
# Graph structure:
#
#   orchestrator ─→ ingestion ─→ parse_doc1 ─┐
#                              └→ parse_doc2 ─┤
#                                             ↓
#                                      parser_barrier
#                                             ↓
#                                      section_mapper
#                                             ↓
#                                    attribute_extractor
#                                             ↓
#                                         comparison
#                                             ↓
#                                          reasoning
#                                             ↓
#                                            END

import logging
from typing import Literal, Optional

from langgraph.graph import StateGraph, END

from config import MODEL_VERSION, CACHE_DB
from core.state import MALDCAState
from core.cache import MALDCACache
from agents.ingestion import ingestion_agent
from agents.parser import parse_doc1_node, parse_doc2_node         # real
from agents.section_mapper import section_mapper_node              # real
from agents.attribute_extractor import attribute_extractor_node    # real
from agents.comparison import comparison_node                      # real
from agents.reasoning import reasoning_node                        # real

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator node — entry point, cache check, routing
# ─────────────────────────────────────────────────────────────────────────────

def make_orchestrator_node(cache: MALDCACache):
    """
    Returns the orchestrator node function with a closure over the cache.
    Checks whether this document pair is already cached before routing.
    """
    def orchestrator_node(state: MALDCAState) -> dict:
        logger.info(
            "=== Orchestrator === pair: (%s, %s)",
            state["country1"], state["country2"],
        )

        # Cache lookup
        cached = cache.get_pair(
            state["doc1_url"], state["doc2_url"], MODEL_VERSION
        )
        if cached:
            logger.info("Cache hit — skipping to reasoning agent")
            return {
                "mdcs_result": cached["mdcs_result"],
                "explanation": cached["explanation"],
                "cache_hit":   True,
                "current_agent": "orchestrator_cache_hit",
            }

        # Validate inputs
        errors = []
        if not state.get("doc1_url"):
            errors.append("doc1_url is missing")
        if not state.get("doc2_url"):
            errors.append("doc2_url is missing")
        if not state.get("country1"):
            errors.append("country1 is missing")
        if not state.get("country2"):
            errors.append("country2 is missing")

        if errors:
            logger.error("Input validation failed: %s", errors)
            return {"errors": errors, "current_agent": "orchestrator_error"}

        return {"cache_hit": False, "current_agent": "orchestrator_ok"}

    return orchestrator_node


def route_from_orchestrator(
    state: MALDCAState,
) -> Literal["cache_hit", "process", "error"]:
    """Conditional edge from orchestrator."""
    if state.get("cache_hit"):
        return "cache_hit"
    if state.get("errors"):
        return "error"
    return "process"



# ─────────────────────────────────────────────────────────────────────────────
# Parser Barrier — explicit fan-in sync node
# Runs ONLY after both parse_doc1 and parse_doc2 complete.
# LangGraph executes this node once both upstream edges are satisfied.
# ─────────────────────────────────────────────────────────────────────────────

def parser_barrier_node(state: MALDCAState) -> dict:
    """
    Sync point after parallel parser execution.
    Validates that both parsers produced output; logs structural warnings.
    Does not modify state — returns empty dict on success.
    """
    errors = []

    if not state.get("doc1_sections"):
        msg = "parser_barrier: doc1_sections is empty after parsing"
        logger.warning(msg)
        errors.append(msg)

    if not state.get("doc2_sections"):
        msg = "parser_barrier: doc2_sections is empty after parsing"
        logger.warning(msg)
        errors.append(msg)

    n1 = state.get("doc1_total_sections", 0)
    n2 = state.get("doc2_total_sections", 0)
    logger.info(
        "parser_barrier: doc1=%d sections, doc2=%d sections", n1, n2
    )

    result: dict = {"current_agent": "parser_barrier"}
    if errors:
        result["errors"] = errors
    return result






# ─────────────────────────────────────────────────────────────────────────────
# Cache write — runs after reasoning, before END
# ─────────────────────────────────────────────────────────────────────────────

def make_cache_write_node(cache: MALDCACache):
    """Write final result to cache (skips if it was a cache hit)."""
    def cache_write_node(state: MALDCAState) -> dict:
        if state.get("cache_hit"):
            return {}   # already in cache

        mdcs_result = state.get("mdcs_result")
        explanation = state.get("explanation", "")

        # Only cache if we have a real MDCS result (not a stub)
        if mdcs_result and mdcs_result.get("note") != "STUB — comparison not yet implemented":
            cache.set_pair(
                url1=state["doc1_url"],
                url2=state["doc2_url"],
                country1=state["country1"],
                country2=state["country2"],
                model_version=MODEL_VERSION,
                mdcs_result=mdcs_result,
                explanation=explanation,
            )
            logger.info(
                "Cached result for (%s, %s)", state["country1"], state["country2"]
            )
        return {}

    return cache_write_node


# ─────────────────────────────────────────────────────────────────────────────
# Graph Assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_graph(cache: MALDCACache) -> "CompiledGraph":
    """
    Assemble and compile the full MALDCA LangGraph pipeline.

    Parallel execution:
      After ingestion, parse_doc1 and parse_doc2 run in parallel.
      parser_barrier is the explicit fan-in sync node — LangGraph waits for
      both parse_doc1 → parser_barrier and parse_doc2 → parser_barrier edges
      before executing parser_barrier.

    Returns a compiled graph ready for .invoke() or .stream().
    """
    workflow = StateGraph(MALDCAState)

    # ── Register nodes ────────────────────────────────────────────────────
    workflow.add_node("orchestrator",         make_orchestrator_node(cache))
    workflow.add_node("ingestion",            ingestion_agent)
    workflow.add_node("parse_doc1",           parse_doc1_node)
    workflow.add_node("parse_doc2",           parse_doc2_node)
    workflow.add_node("parser_barrier",       parser_barrier_node)
    workflow.add_node("section_mapper",       section_mapper_node)
    workflow.add_node("attribute_extractor",  attribute_extractor_node)
    workflow.add_node("comparison",           comparison_node)
    workflow.add_node("reasoning",            reasoning_node)
    workflow.add_node("cache_write",          make_cache_write_node(cache))

    # ── Entry point ───────────────────────────────────────────────────────
    workflow.set_entry_point("orchestrator")

    # ── Conditional routing from orchestrator ─────────────────────────────
    workflow.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "cache_hit": "reasoning",   # skip straight to explanation
            "process":   "ingestion",   # full pipeline
            "error":     END,           # input validation failure
        },
    )

    # ── Sequential pipeline ───────────────────────────────────────────────
    workflow.add_edge("ingestion", "parse_doc1")   # fan-out
    workflow.add_edge("ingestion", "parse_doc2")   # fan-out (parallel)

    workflow.add_edge("parse_doc1", "parser_barrier")   # fan-in
    workflow.add_edge("parse_doc2", "parser_barrier")   # fan-in (sync)

    workflow.add_edge("parser_barrier",      "section_mapper")
    workflow.add_edge("section_mapper",      "attribute_extractor")
    workflow.add_edge("attribute_extractor", "comparison")
    workflow.add_edge("comparison",          "reasoning")
    workflow.add_edge("reasoning",           "cache_write")
    workflow.add_edge("cache_write",         END)

    return workflow.compile()


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton — reuse one graph + cache across batch runs
# ─────────────────────────────────────────────────────────────────────────────

_cache: Optional[MALDCACache] = None
_graph = None


def get_pipeline():
    """Return (graph, cache) — builds once, reuses after."""
    global _cache, _graph
    if _cache is None:
        _cache = MALDCACache(CACHE_DB)
    if _graph is None:
        _graph = build_graph(_cache)
    return _graph, _cache
