
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError

from langgraph.graph import StateGraph, START, END

from app.state import ResearchState
from app.tools import web_search


# =====================================
# 1. CONFIGURATION
# =====================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing in .env")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.1-flash-lite"

MAX_RETRIES = 3


# =====================================
# 2. GEMINI FUNCTION WITH RETRY
# =====================================

def ask_gemini(prompt):

    for attempt in range(MAX_RETRIES):

        try:
            print(
                f"\nGemini request: Attempt "
                f"{attempt + 1}/{MAX_RETRIES}"
            )

            start = time.time()

            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={
                    "max_output_tokens": 1024,
                    "temperature": 0.3
                }
            )

            elapsed = time.time() - start

            print(
                f"Gemini completed in {elapsed:.2f} seconds"
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response"
                )

            return response.text

        except ServerError as e:

            print(f"Gemini server error: {e}")

            if attempt == MAX_RETRIES - 1:
                print("Gemini is still unavailable.")
                raise

            wait_time = 5 * (attempt + 1)

            print(f"Retrying in {wait_time} seconds...")

            time.sleep(wait_time)

        except Exception as e:

            print(f"Gemini Error: {e}")
            raise


# =====================================
# 3. PLANNING AGENT
# =====================================

def planning_agent(state):

    print("\n[1/4] Planning Agent Started")

    question = state["question"]

    plan = ask_gemini(
        f"""
        You are an intelligent research planning agent.

        Research question:
        {question}

        Create a short research plan.

        Provide exactly 3 useful web search queries.

        Keep the response concise and practical.
        """
    )

    print("Planning Agent Completed")

    return {"plan": plan}


# =====================================
# 4. WEB RESEARCH AGENT
# =====================================

def research_agent(state):

    print("\n[2/4] Web Research Agent Started")

    question = state["question"]

    print("Searching the web using Tavily...")

    start = time.time()

    results = web_search(question)

    elapsed = time.time() - start

    print(f"Tavily completed in {elapsed:.2f} seconds")

    print(f"Found {len(results)} search results")

    # Keep only useful information
    short_results = [
        {
            "title": item.get("title", ""),
            "content": item.get("content", "")[:800],
            "url": item.get("url", "")
        }
        for item in results
    ]

    print("Web Research Agent Completed")

    return {
        "search_results": short_results,
        "search_count": 1
    }


# =====================================
# 5. ANALYSIS AND DECISION AGENT
# =====================================

def analysis_agent(state):

    print("\n[3/4] Analysis and Decision Agent Started")

    question = state["question"]

    plan = state.get("plan", "")

    results = state.get("search_results", [])

    analysis_and_decision = ask_gemini(
        f"""
        You are an expert research analysis
        and decision-making agent.

        Research question:
        {question}

        Research plan:
        {plan}

        Web research results:
        {results}

        Perform the following tasks:

        PART 1: RESEARCH ANALYSIS

        1. Main findings.
        2. Important comparisons.
        3. Missing information.
        4. Reliability of the evidence.

        PART 2: DECISION MAKING

        1. Best available option.
        2. Reasons for choosing it.
        3. Advantages and disadvantages.
        4. Limitations and uncertainty.

        Be concise and factual.

        Do not invent facts.
        Clearly mention uncertainty if evidence is insufficient.
        """
    )

    print("Analysis and Decision Completed")

    return {
        "analysis": analysis_and_decision,
        "decision": analysis_and_decision
    }


# =====================================
# 6. REPORT GENERATION AGENT
# =====================================

def report_agent(state):

    print("\n[4/4] Report Generation Agent Started")

    report = ask_gemini(
        f"""
        You are a professional research report
        generation agent.

        Research question:
        {state['question']}

        Research plan:
        {state['plan']}

        Analysis:
        {state['analysis']}

        Decision:
        {state['decision']}

        Web search results:
        {state['search_results']}

        Generate a professional research report.

        Include:

        1. Executive Summary
        2. Research Findings
        3. Important Comparisons
        4. Final Recommendation
        5. Source URLs
        6. Limitations

        Use clear headings and concise language.

        Only include URLs present in the search results.
        Do not invent information or references.
        """
    )

    print("Report Generation Completed")

    return {"report": report}


# =====================================
# 7. LANGGRAPH WORKFLOW
# =====================================

graph = StateGraph(ResearchState)

graph.add_node("planning", planning_agent)

graph.add_node("research", research_agent)

graph.add_node("analysis", analysis_agent)

graph.add_node("report", report_agent)


# Workflow connections

graph.add_edge(START, "planning")

graph.add_edge("planning", "research")

graph.add_edge("research", "analysis")

graph.add_edge("analysis", "report")

graph.add_edge("report", END)


# Compile graph

research_agent_graph = graph.compile()


# =====================================
# 8. RUN THE AGENT
# =====================================

def run_agent(question):

    print("\n================================")
    print("AUTONOMOUS RESEARCH AGENT STARTED")
    print("================================")

    start = time.time()

    result = research_agent_graph.invoke({

        "question": question,

        "plan": "",

        "search_results": [],

        "analysis": "",

        "decision": "",

        "report": "",

        "search_count": 0

    })

    elapsed = time.time() - start

    print("\n================================")
    print("RESEARCH COMPLETED SUCCESSFULLY")
    print(f"Total Execution Time: {elapsed:.2f} seconds")
    print("================================")

    return result
