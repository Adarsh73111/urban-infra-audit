import sys
import json
import logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VIOLATION_TEMPLATES = {
    "crack": {
        "clause": "NBC Clause 6.1.4 / CPWD 14.1",
        "authority": "PWD Structural Division",
        "timeline": "48 hours for assessment, 30 days for repair",
        "penalty": "Rs. 25,000 + repair cost recovery"
    },
    "pothole": {
        "clause": "NBC Clause 3.4.1 / IRC:116",
        "authority": "Municipal Corporation Road Department",
        "timeline": "48 hours arterial roads, 7 days internal roads",
        "penalty": "Rs. 5,000 per day"
    },
    "spalling": {
        "clause": "NBC Clause 6.2.1 / CPWD 14.2",
        "authority": "PWD Structural Division",
        "timeline": "30 days",
        "penalty": "Rs. 10,000 + repair cost recovery"
    },
    "waterlogging": {
        "clause": "NBC Clause 9.2.1 / IRC:SP:16",
        "authority": "PWD Drainage Division",
        "timeline": "24 hours",
        "penalty": "Rs. 2,500 per day"
    },
    "exposed_rebar": {
        "clause": "NBC Clause 6.2.4",
        "authority": "PWD Structural Division",
        "timeline": "30 days",
        "penalty": "Rs. 10,000 + repair cost recovery"
    },
    "no_damage": {
        "clause": "N/A",
        "authority": "N/A",
        "timeline": "N/A",
        "penalty": "N/A"
    }
}

class RAGChain:
    def __init__(self, faiss_index_path=None):
        self.store = VectorStore()
        index_path = faiss_index_path or "/home/ssm-user/urban-infra-audit/data/faiss_index"
        if Path(index_path).exists():
            self.store.load(index_path)
            logger.info("Vector store loaded successfully")
        else:
            logger.warning("No vector store found - building from scratch")
            docs = list(Path("/home/ssm-user/urban-infra-audit/data/rag_docs").glob("*.txt"))
            self.store.add_documents(docs)
            self.store.save(index_path)

    def retrieve_relevant_clauses(self, damage_class, severity_score, location):
        queries = [
            f"{damage_class} repair timeline penalty",
            f"{damage_class} violation clause",
            f"severity {damage_class} remediation"
        ]
        all_results = []
        seen_chunks = set()
        for query in queries:
            results = self.store.search(query, top_k=3)
            for r in results:
                chunk_preview = r["chunk"][:100]
                if chunk_preview not in seen_chunks:
                    seen_chunks.add(chunk_preview)
                    all_results.append(r)
        all_results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return all_results[:5]

    def generate_violation_notice(self, cv_result):
        damage_class = cv_result["classification"]["damage_class"]
        severity = cv_result["severity"]
        location = cv_result.get("location", "Unknown")
        image_name = cv_result.get("image_name", "Unknown")

        if damage_class == "no_damage":
            return {
                "violation_detected": False,
                "message": "No infrastructure violation detected",
                "image": image_name,
                "location": location
            }

        template = VIOLATION_TEMPLATES.get(damage_class, VIOLATION_TEMPLATES["crack"])
        retrieved = self.retrieve_relevant_clauses(damage_class, severity["score"], location)

        retrieved_text = "\n".join([
            f"- {r['chunk'][:200]}" for r in retrieved[:3]
        ])

        notice = {
            "violation_detected": True,
            "notice_type": "INFRASTRUCTURE VIOLATION NOTICE",
            "image": image_name,
            "location": location,
            "damage_details": {
                "type": damage_class.replace("_", " ").title(),
                "severity": f"{severity['score']}/5 - {severity['label']}",
                "affected_area": f"{severity['affected_area_pct']}%",
                "action_required": cv_result.get("action_required", True),
                "priority": cv_result.get("priority", "HIGH")
            },
            "legal_basis": {
                "applicable_clause": template["clause"],
                "responsible_authority": template["authority"],
                "remediation_timeline": template["timeline"],
                "penalty_if_delayed": template["penalty"]
            },
            "retrieved_clauses": retrieved_text,
            "recommended_action": self._get_recommendation(damage_class, severity["score"]),
            "compliance_deadline": self._get_deadline(template["timeline"])
        }
        return notice

    def _get_recommendation(self, damage_class, severity_score):
        recommendations = {
            "crack": [
                "Monitor and document crack width",
                "Engage structural engineer for assessment",
                "Apply crack sealant for Class B cracks",
                "Full structural repair required",
                "EMERGENCY: Immediate evacuation and repair"
            ],
            "pothole": [
                "Mark with safety cones",
                "Schedule cold mix temporary repair",
                "Hot mix permanent repair required",
                "Full pavement reconstruction needed",
                "EMERGENCY: Close road section immediately"
            ],
            "waterlogging": [
                "Clear drain blockage",
                "Inspect and clean drainage network",
                "Repair damaged drainage infrastructure",
                "Full drainage system overhaul required",
                "EMERGENCY: Pump out water, inspect foundations"
            ],
            "spalling": [
                "Document and monitor",
                "Apply protective coating",
                "Patch repair with polymer mortar",
                "Full concrete replacement required",
                "EMERGENCY: Shore up structure immediately"
            ],
            "exposed_rebar": [
                "Apply temporary protective coating",
                "Clean and prime exposed bars",
                "Full concrete cover restoration",
                "Structural assessment and repair",
                "EMERGENCY: Structural integrity compromised"
            ]
        }
        recs = recommendations.get(damage_class, recommendations["crack"])
        idx = min(severity_score - 1, len(recs) - 1)
        return recs[idx]

    def _get_deadline(self, timeline_str):
        from datetime import datetime, timedelta
        now = datetime.utcnow()
        if "24 hours" in timeline_str:
            deadline = now + timedelta(hours=24)
        elif "48 hours" in timeline_str:
            deadline = now + timedelta(hours=48)
        elif "7 days" in timeline_str:
            deadline = now + timedelta(days=7)
        elif "30 days" in timeline_str:
            deadline = now + timedelta(days=30)
        else:
            deadline = now + timedelta(days=7)
        return deadline.strftime("%Y-%m-%d %H:%M UTC")

if __name__ == "__main__":
    chain = RAGChain()
    test_cv_result = {
        "image_name": "crack_test_001.jpg",
        "location": "Delhi, Ward 42, Rohini Sector 7",
        "classification": {
            "damage_class": "pothole",
            "confidence": 0.87,
            "above_threshold": True,
            "all_probabilities": {}
        },
        "severity": {
            "score": 4,
            "label": "Severe",
            "affected_area_pct": 65.0,
            "edge_density": 0.72,
            "composite_score": 0.68
        },
        "action_required": True,
        "priority": "HIGH"
    }
    print("\nGenerating violation notice...")
    notice = chain.generate_violation_notice(test_cv_result)
    print(json.dumps(notice, indent=2))
    print("\nRAG chain ready")
