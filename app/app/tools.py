
import os
import time

from tavily import TavilyClient
from dotenv import load_dotenv


# =====================================
# 1. CONFIGURATION
# =====================================

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    raise ValueError("TAVILY_API_KEY is missing in .env")


# =====================================
# 2. INITIALIZE TAVILY CLIENT
# =====================================

tavily = TavilyClient(
    api_key=api_key
)


# =====================================
# 3. WEB SEARCH FUNCTION
# =====================================

def web_search(query):

    print("\n================================")
    print("TAVILY WEB SEARCH STARTED")
    print("================================")

    start = time.time()

    try:

        results = tavily.search(
            query=query,
            max_results=3,
            search_depth="basic"
        )

        elapsed = time.time() - start

        print("Web search completed successfully!")

        print(f"Results found: {len(results.get('results', []))}")

        print(f"Tavily execution time: {elapsed:.2f} seconds")

        return results.get("results", [])

    except Exception as e:

        print("Tavily Search Error:", e)

        raise
