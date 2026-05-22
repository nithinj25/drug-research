"""
Test the ML integration via the running API.
Run: python scripts/test_ml_integration.py
Requires: uvicorn api:app already running on localhost:8000
"""
import sys
import json

try:
    import requests
except ImportError:
    print("requests not installed. Run: pip install requests")
    sys.exit(1)

BASE_URL = "http://localhost:8000"


def main():
    print(f"Testing ML integration via {BASE_URL}/discover ...\n")
    payload = {"drug_name": "sildenafil"}

    try:
        response = requests.post(f"{BASE_URL}/discover", json=payload, timeout=300)
    except requests.ConnectionError:
        print(f"ERROR: Could not connect to {BASE_URL}.")
        print("  Start it with: uvicorn api:app --reload --port 8000")
        sys.exit(1)

    if response.status_code != 200:
        print(f"ERROR: HTTP {response.status_code}\n{response.text[:500]}")
        sys.exit(1)

    data = response.json()
    candidates = data.get('data', {}).get('candidates', [])

    if not candidates:
        print("No candidates returned.")
        sys.exit(0)

    first = candidates[0]
    print(f"First candidate: {first.get('indication', 'unknown')}")
    print(f"  Tier: {first.get('tier')}")
    print(f"  Composite score: {first.get('composite_score')}")

    ml_scores = first.get('ml_scores')
    if ml_scores is None:
        print("\nFAIL: 'ml_scores' key missing from candidate result.")
        sys.exit(1)

    print("\n  ml_scores:")
    for k, v in ml_scores.items():
        print(f"    {k}: {v}")

    ml_summary = data.get('ml_summary', [])
    if ml_summary:
        print(f"\nml_summary ({len(ml_summary)} entries):")
        print(json.dumps(ml_summary[0], indent=2))

    print("\nPASS: ml_scores present in response.")


if __name__ == '__main__':
    main()
