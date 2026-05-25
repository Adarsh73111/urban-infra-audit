import sys
import json
import logging
import uuid
from pathlib import Path
from datetime import datetime
import boto3
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import shutil
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent / "cv_pipeline"))
sys.path.insert(0, str(Path(__file__).parent.parent / "rag_pipeline"))

from pipeline import InfrastructureAuditPipeline
from rag_chain import RAGChain

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Urban Infrastructure Audit API",
    description="AI-powered infrastructure damage detection and compliance reporting",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Initialize pipelines at startup
cv_pipeline = None
rag_chain = None
s3_client = None

@app.on_event("startup")
async def startup():
    global cv_pipeline, rag_chain, s3_client
    logger.info("Loading CV pipeline...")
    cv_pipeline = InfrastructureAuditPipeline(confidence_threshold=0.5)
    logger.info("Loading RAG chain...")
    rag_chain = RAGChain()
    logger.info("Connecting to S3...")
    s3_client = boto3.client("s3", region_name="ap-south-1")
    logger.info("All services ready")

class InspectionResponse(BaseModel):
    inspection_id: str
    timestamp: str
    location: str
    cv_result: dict
    violation_notice: dict
    s3_image_url: Optional[str] = None

@app.get("/")
def root():
    return {
        "service": "Urban Infrastructure Audit API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": ["/inspect", "/health", "/docs"]
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "cv_pipeline": cv_pipeline is not None,
        "rag_chain": rag_chain is not None,
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/inspect", response_model=InspectionResponse)
async def inspect_image(
    file: UploadFile = File(...),
    location: str = Form(default="Unknown Location"),
    ward: str = Form(default="Unknown Ward")
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    inspection_id = str(uuid.uuid4())[:8]
    full_location = f"{location}, {ward}"

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        logger.info(f"Processing inspection {inspection_id}")
        cv_result = cv_pipeline.process_image(tmp_path, location=full_location)
        violation_notice = rag_chain.generate_violation_notice(cv_result)

        s3_url = None
        try:
            s3_key = f"inspections/{inspection_id}/{file.filename}"
            s3_client.upload_file(
                str(tmp_path),
                "urban-infra-raw-images",
                s3_key
            )
            s3_url = f"s3://urban-infra-raw-images/{s3_key}"
            logger.info(f"Image uploaded to {s3_url}")
        except Exception as e:
            logger.warning(f"S3 upload failed: {e}")

        return InspectionResponse(
            inspection_id=inspection_id,
            timestamp=datetime.utcnow().isoformat(),
            location=full_location,
            cv_result=cv_result,
            violation_notice=violation_notice,
            s3_image_url=s3_url
        )

    finally:
        tmp_path.unlink(missing_ok=True)

@app.get("/stats")
def get_stats():
    try:
        s3 = boto3.client("s3", region_name="ap-south-1")
        response = s3.list_objects_v2(
            Bucket="urban-infra-raw-images",
            Prefix="inspections/"
        )
        total = response.get("KeyCount", 0)
    except Exception:
        total = 0
    return {
        "total_inspections": total,
        "timestamp": datetime.utcnow().isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
