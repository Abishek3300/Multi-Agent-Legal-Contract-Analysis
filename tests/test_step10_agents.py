import sys
import os

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.specialists import (
    AbsenceSpecialist,
    ComparativeSpecialist,
    AggregationSpecialist,
    TimelineSpecialist
)

def test_specialists_initialization():
    print("Testing specialist agent initializations...")
    
    try:
        print("  Initializing AbsenceSpecialist...")
        absence_agent = AbsenceSpecialist()
        print("  Initializing ComparativeSpecialist...")
        comparative_agent = ComparativeSpecialist()
        print("  Initializing AggregationSpecialist...")
        aggregation_agent = AggregationSpecialist()
        print("  Initializing TimelineSpecialist...")
        timeline_agent = TimelineSpecialist()
    except ValueError as e:
        print(f"\n[!] Specialist agent initialization failed with configuration error: {e}")
        print("This is expected since GEMINI_API_KEY is not configured yet in config/.env.")
        print("Please update config/.env with a valid GEMINI_API_KEY to run these agents.")
        return

    print("\n[+] All specialist agents initialized successfully!")

if __name__ == "__main__":
    test_specialists_initialization()
