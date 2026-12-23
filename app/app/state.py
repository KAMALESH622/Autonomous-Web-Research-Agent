from typing import TypedDict

class ResearchState(TypedDict):
    question: str
    plan: str
    search_results: list
    analysis: str
    decision: str
    report: str
    search_count: int