import sys
import os

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from query.pipeline import QueryPipeline

def test_query_pipeline_initialization():
    print("Testing QueryPipeline initialization...")
    
    try:
        pipeline = QueryPipeline()
        print("  QueryPipeline initialized successfully!")
    except ValueError as e:
        print(f"\n[!] QueryPipeline initialization failed with configuration error: {e}")
        print("This is expected since GEMINI_API_KEY is not configured yet in config/.env.")
        print("Please update config/.env with a valid GEMINI_API_KEY to run the query pipeline.")
        return

    print("\n[+] QueryPipeline verification passed successfully!")

if __name__ == "__main__":
    test_query_pipeline_initialization()
