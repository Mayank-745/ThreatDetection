from fastapi import APIRouter, UploadFile, File
from pathlib import Path
import shutil

from backend.services.forensic_service import analyze

router = APIRouter(prefix="/forensics", tags=["Forensics"])

UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@router.post("/analyze")
async def analyze_log(file: UploadFile = File(...)):
    """
    Upload a log file and run forensic analysis.
    """

    saved_path = UPLOAD_DIR / file.filename

    with saved_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = analyze(saved_path, file.filename)

    return result