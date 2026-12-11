"""FastAPI application for HSS-IAD Inspection System (Phase 7)."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from inspector.config import (
    CATEGORIES,
    CONFIGS_DIR,
    DATA_DIR,
    MODELS_DIR,
    ROOT_DIR,
    load_category_config,
    validate_category,
)
from service.db import (
    STORAGE_DIR,
    InspectionRecord,
    ModelRunRecord,
    ReviewRecord,
    SessionLocal,
    init_db,
)
from service.pipeline import InspectionEngine

DATASET_ROOT = Path(
    os.environ.get("HSS_DATASET_ROOT", str(ROOT_DIR / "HSS-IAD" / "HSS-IAD"))
)
MANIFEST_PATH = DATA_DIR / "manifest.csv"

app = FastAPI(
    title="HSS-IAD Industrial Inspection API",
    version="1.0.0",
    description="Heterogeneous Metallic Components Visual Anomaly Detection & Defect Localization Service.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine_singleton: InspectionEngine | None = None


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_engine() -> InspectionEngine:
    global engine_singleton
    if engine_singleton is None:
        engine_singleton = InspectionEngine(MANIFEST_PATH, DATASET_ROOT)
    return engine_singleton


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    eng = get_engine()
    # Record loaded model snapshot in model_runs
    db = SessionLocal()
    try:
        for info in eng.registry.list_models():
            if info.artifact_path is not None or info.model_type == "patchcore":
                db.add(
                    ModelRunRecord(
                        model_type=info.model_type,
                        category=info.category,
                        version=info.version,
                        artifact_path=str(info.artifact_path or ""),
                        loaded=1 if info.loaded else 0,
                        metrics_json=json.dumps(info.metadata.get("metrics_val", {})),
                    )
                )
        db.commit()
    finally:
        db.close()


def _serialize_inspection(rec: InspectionRecord, reviews: list[ReviewRecord] | None = None) -> dict[str, Any]:
    return {
        "id": rec.id,
        "category": rec.category,
        "kind": rec.kind,
        "camera": rec.camera,
        "operator": rec.operator,
        "batch_id": rec.batch_id,
        "timestamp": rec.created_at.isoformat() if rec.created_at else "",
        "verdict": rec.effective_verdict,
        "ai_verdict": rec.ai_verdict,
        "score": rec.score,
        "confidence": rec.confidence,
        "latency_ms": rec.latency_ms,
        "reason_codes": json.loads(rec.reason_codes_json or "[]"),
        "explanation": rec.explanation,
        "model_versions": json.loads(rec.model_versions_json or "{}"),
        "thresholds": json.loads(rec.thresholds_json or "{}"),
        "branch_outputs": json.loads(rec.branch_outputs_json or "{}"),
        "image_url": f"/api/storage/{rec.image_rel_path}" if rec.image_rel_path else "",
        "heatmap_url": f"/api/storage/{rec.heatmap_rel_path}" if rec.heatmap_rel_path else "",
        "mask_url": f"/api/storage/{rec.mask_rel_path}" if rec.mask_rel_path else "",
        "overlay_url": f"/api/storage/{rec.overlay_rel_path}" if rec.overlay_rel_path else "",
        "review_status": rec.review_status,
        "reviews": [
            {
                "id": rv.id,
                "original_verdict": rv.original_verdict,
                "reviewer_decision": rv.reviewer_decision,
                "reason": rv.reason,
                "reviewer": rv.reviewer,
                "created_at": rv.created_at.isoformat() if rv.created_at else "",
            }
            for rv in (reviews or [])
        ],
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "hss-iad-inspector"}


@app.get("/api/categories")
def list_categories() -> list[dict[str, Any]]:
    out = []
    for cat, meta in CATEGORIES.items():
        cfg = load_category_config(cat)
        out.append(
            {
                "id": cat,
                "display_name": meta["display_name"],
                "kind": meta["kind"],
                "geometry_enabled": meta["geometry_enabled"],
                "has_fg_mask": meta["has_fg_mask"],
                "native_resolution": meta["native_resolution"],
                "input_size": list(cfg.input_size),
                "anomaly_model": cfg.anomaly_model,
                "anomaly_threshold": cfg.anomaly_threshold,
                "review_margin": cfg.review_margin,
                "yolo_conf_threshold": cfg.yolo_conf_threshold,
                "fusion_mode": cfg.fusion_mode,
            }
        )
    return out


@app.post("/api/inspect")
@app.post("/inspect")
async def inspect_image(
    category: str = Form("Casting_class1"),
    preferred_model: str | None = Form(None),
    camera: str = Form("Web Upload"),
    operator: str = Form("Quality Engineer"),
    batch_id: str = Form("LIVE-001"),
    sample_path: str | None = Form(None),
    file: UploadFile | None = File(None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if category != "auto":
        try:
            validate_category(category)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    img: Image.Image | None = None
    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")
    elif sample_path:
        # Guard against ever exposing locked `test` split through the sample runner
        if MANIFEST_PATH.is_file():
            df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
            match = df[df["image_path"] == sample_path]
            if not match.empty and match.iloc[0]["split"] == "test":
                raise HTTPException(
                    status_code=403,
                    detail="Locked `test` split samples cannot be inspected in interactive mode.",
                )
        full_p = (DATASET_ROOT / sample_path).resolve()
        if not full_p.is_file() or DATASET_ROOT.resolve() not in full_p.parents:
            raise HTTPException(status_code=404, detail="Sample image not found.")
        img = Image.open(full_p)
        img.load()
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded `file` or `sample_path`.")

    eng = get_engine()
    res = eng.run_inspection(
        image=img,
        category=category,
        preferred_anomaly_model=preferred_model or None,
        camera=camera,
        operator=operator,
        batch_id=batch_id,
    )

    rec = InspectionRecord(
        id=res["id"],
        category=res["category"],
        kind=res["kind"],
        camera=res["camera"],
        operator=res["operator"],
        batch_id=res["batch_id"],
        ai_verdict=res["ai_verdict"],
        effective_verdict=res["verdict"],
        score=res["score"],
        confidence=res["confidence"],
        latency_ms=res["latency_ms"],
        reason_codes_json=json.dumps(res["reason_codes"]),
        explanation=res["explanation"],
        model_versions_json=json.dumps(res["model_versions"]),
        thresholds_json=json.dumps(res["thresholds"]),
        branch_outputs_json=json.dumps(res["branch_outputs"]),
        image_rel_path=res["paths"]["image_rel_path"],
        heatmap_rel_path=res["paths"]["heatmap_rel_path"],
        mask_rel_path=res["paths"]["mask_rel_path"],
        overlay_rel_path=res["paths"]["overlay_rel_path"],
        review_status="PENDING" if res["verdict"] == "REVIEW" else "NONE",
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return _serialize_inspection(rec)


@app.get("/api/inspections")
@app.get("/inspections")
def list_inspections(
    search: str | None = None,
    category: str | None = None,
    result: str | None = None,
    operator: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    stmt = select(InspectionRecord).order_by(desc(InspectionRecord.created_at)).limit(limit)
    rows = db.execute(stmt).scalars().all()
    out: list[dict[str, Any]] = []
    term = search.strip().lower() if search else ""
    for r in rows:
        if category and category != "ALL" and r.category != category:
            continue
        if result and result != "ALL" and r.effective_verdict != result:
            continue
        if operator and operator != "ALL" and r.operator != operator:
            continue
        if term and term not in f"{r.id} {r.category} {r.batch_id} {r.explanation}".lower():
            continue
        out.append(_serialize_inspection(r))
    return out


@app.get("/api/inspections/{inspection_id}")
@app.get("/inspections/{inspection_id}")
def get_inspection(inspection_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rec = db.get(InspectionRecord, inspection_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection {inspection_id} not found")
    reviews = (
        db.execute(
            select(ReviewRecord)
            .where(ReviewRecord.inspection_id == inspection_id)
            .order_by(desc(ReviewRecord.created_at))
        )
        .scalars()
        .all()
    )
    return _serialize_inspection(rec, reviews=reviews)


class ReviewPayload(BaseModel):
    inspection_id: str | None = None
    decision: str  # NORMAL | ANOMALOUS | REINSPECT
    reason: str = ""
    reviewer: str = "Quality Engineer"


@app.post("/api/review/{inspection_id}")
@app.post("/api/review")
@app.post("/review")
def submit_review(
    payload: ReviewPayload,
    inspection_id: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    iid = inspection_id or payload.inspection_id
    if not iid:
        raise HTTPException(status_code=400, detail="inspection_id is required")
    rec = db.get(InspectionRecord, iid)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection {iid} not found")

    decision = payload.decision.upper()
    if decision not in {"NORMAL", "ANOMALOUS", "REINSPECT", "PASS", "DEFECT"}:
        raise HTTPException(status_code=400, detail=f"Invalid review decision: {payload.decision}")
    norm_decision = (
        "NORMAL"
        if decision == "PASS"
        else ("ANOMALOUS" if decision == "DEFECT" else decision)
    )

    # Log override without ever deleting or mutating ai_verdict!
    rv = ReviewRecord(
        inspection_id=iid,
        original_verdict=rec.ai_verdict,
        reviewer_decision=norm_decision,
        reason=payload.reason,
        reviewer=payload.reviewer,
    )
    db.add(rv)
    if norm_decision in {"NORMAL", "ANOMALOUS"}:
        rec.effective_verdict = norm_decision
    rec.review_status = f"OVERRIDDEN:{norm_decision}" if norm_decision != rec.ai_verdict else "CONFIRMED"
    db.commit()
    return {
        "ok": True,
        "inspection_id": iid,
        "original_ai_verdict": rec.ai_verdict,
        "effective_verdict": rec.effective_verdict,
        "review_status": rec.review_status,
    }


@app.get("/api/review-queue")
def get_review_queue(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    stmt = (
        select(InspectionRecord)
        .where(
            (InspectionRecord.effective_verdict == "REVIEW")
            | (InspectionRecord.review_status.like("OVERRIDDEN:%"))
            | (InspectionRecord.review_status == "PENDING")
        )
        .order_by(desc(InspectionRecord.created_at))
    )
    rows = db.execute(stmt).scalars().all()
    return [_serialize_inspection(r) for r in rows]


@app.get("/api/models")
@app.get("/models")
def list_models() -> dict[str, Any]:
    eng = get_engine()
    infos = eng.registry.list_models()
    items = [
        {
            "model_type": i.model_type,
            "category": i.category,
            "loaded": i.loaded,
            "backend": i.backend,
            "version": i.version,
            "threshold": i.threshold,
            "artifact_path": i.artifact_path.relative_to(ROOT_DIR).as_posix()
            if i.artifact_path and ROOT_DIR in i.artifact_path.parents
            else (str(i.artifact_path) if i.artifact_path else None),
            "detail": i.detail,
            "metrics_val": i.metadata.get("metrics_val", {}),
        }
        for i in infos
    ]
    loaded_count = sum(1 for x in items if x["loaded"])
    return {
        "models_dir": MODELS_DIR.as_posix(),
        "loaded_count": loaded_count,
        "total_slots": len(items),
        "items": items,
    }


@app.post("/api/models/reload")
def reload_models() -> dict[str, Any]:
    eng = get_engine()
    eng.reload_models()
    res = list_models()
    return {"ok": True, **res}


@app.post("/api/models/upload")
async def upload_model_file(
    model_type: str = Form(...),
    category: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if model_type not in {"patchcore", "efficientad", "dinomaly", "uniad", "yolo_seg"}:
        raise HTTPException(status_code=400, detail=f"Invalid model_type: {model_type}")
    if category != "unified":
        validate_category(category)
    filename = Path(file.filename or "model.onnx").name
    if Path(filename).suffix.lower() not in {".onnx", ".pt", ".ckpt", ".pth", ".json"}:
        raise HTTPException(
            status_code=400,
            detail="Only .onnx, .pt, .ckpt, .pth, or metadata .json files are accepted.",
        )

    dest_dir = MODELS_DIR / model_type / category
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename
    with dest_path.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    eng = get_engine()
    eng.reload_models()
    return {"ok": True, "saved_to": dest_path.as_posix(), "status": list_models()}


@app.get("/api/dataset")
def get_dataset_stats() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return {"available": False, "detail": "manifest.csv not generated yet."}
    summary = json.loads((DATA_DIR / "summary.json").read_text(encoding="utf-8"))
    counts_df = pd.read_csv(DATA_DIR / "category_counts.csv")
    area_df = pd.read_csv(DATA_DIR / "defect_area_stats.csv")
    return {
        "available": True,
        "summary": summary,
        "categories": counts_df.to_dict(orient="records"),
        "defect_area_stats": area_df.to_dict(orient="records"),
    }


@app.get("/api/samples")
def get_val_samples(category: str | None = None, limit_per_cat: int = 8) -> list[dict[str, Any]]:
    """Return validation-split sample images (`val` only, never `test`) for one-click UI testing."""
    if not MANIFEST_PATH.is_file() or not DATASET_ROOT.is_dir():
        return []
    df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
    val_df = df[df["split"] == "val"]
    if category and category != "ALL":
        val_df = val_df[val_df["category"] == category]

    samples: list[dict[str, Any]] = []
    for cat, sub in val_df.groupby("category"):
        def_rows = sub[sub["label"] == "defective"].head(limit_per_cat // 2)
        good_rows = sub[sub["label"] == "good"].head(limit_per_cat // 2)
        for _, r in pd.concat([def_rows, good_rows]).iterrows():
            samples.append(
                {
                    "category": str(r["category"]),
                    "kind": str(r["kind"]),
                    "label": str(r["label"]),
                    "image_path": str(r["image_path"]),
                    "filename": Path(r["image_path"]).name,
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "defect_area_frac": float(r["defect_area_frac"]),
                    "preview_url": f"/api/sample-image?path={r['image_path']}",
                }
            )
    return samples


@app.get("/api/sample-image")
def serve_sample_image(path: str) -> FileResponse:
    if MANIFEST_PATH.is_file():
        df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
        match = df[df["image_path"] == path]
        if not match.empty and match.iloc[0]["split"] == "test":
            raise HTTPException(status_code=403, detail="Test split images are locked.")
    full_p = (DATASET_ROOT / path).resolve()
    if not full_p.is_file() or DATASET_ROOT.resolve() not in full_p.parents:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(full_p)


@app.get("/api/dashboard")
def get_dashboard(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.execute(select(InspectionRecord).order_by(desc(InspectionRecord.created_at))).scalars().all()
    total = len(rows)
    normal = sum(1 for r in rows if r.effective_verdict == "NORMAL")
    anomalous = sum(1 for r in rows if r.effective_verdict == "ANOMALOUS")
    review = sum(1 for r in rows if r.effective_verdict == "REVIEW")
    avg_ms = sum(r.latency_ms for r in rows) / total if total else 0.0
    by_cat: dict[str, dict[str, int]] = {}
    for r in rows:
        bucket = by_cat.setdefault(r.category, {"total": 0, "anomalous": 0})
        bucket["total"] += 1
        if r.effective_verdict == "ANOMALOUS":
            bucket["anomalous"] += 1

    eng = get_engine()
    loaded_models = sum(1 for i in eng.registry.list_models() if i.loaded)
    return {
        "total_inspected": total,
        "normal": normal,
        "anomalous": anomalous,
        "review_required": review,
        "pass_rate": round((normal / total) * 100.0, 2) if total else 0.0,
        "avg_latency_ms": round(avg_ms, 1),
        "loaded_models": loaded_models,
        "category_breakdown": [
            {"category": k, "total": v["total"], "anomalous": v["anomalous"]}
            for k, v in sorted(by_cat.items())
        ],
        "recent": [_serialize_inspection(r) for r in rows[:10]],
    }


@app.get("/api/reports")
def get_reports(
    category: str | None = None,
    result: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    items = list_inspections(category=category, result=result, limit=500, db=db)
    return {"count": len(items), "items": items}


@app.get("/api/reports/export/csv")
def export_reports_csv(
    category: str | None = None,
    result: str | None = None,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    items = list_inspections(category=category, result=result, limit=500, db=db)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "timestamp",
            "category",
            "kind",
            "ai_verdict",
            "effective_verdict",
            "score",
            "reason_codes",
            "latency_ms",
            "operator",
            "review_status",
        ]
    )
    for it in items:
        writer.writerow(
            [
                it["id"],
                it["timestamp"],
                it["category"],
                it["kind"],
                it["ai_verdict"],
                it["verdict"],
                it["score"],
                ";".join(it["reason_codes"]),
                it["latency_ms"],
                it["operator"],
                it["review_status"],
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=hss-iad-inspection-report.csv"},
    )


@app.get("/api/reports/export/pdf")
def export_reports_pdf(
    category: str | None = None,
    result: str | None = None,
    db: Session = Depends(get_db),
) -> Response:
    items = list_inspections(category=category, result=result, limit=50, db=db)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    y = h - 48
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "HSS-IAD Visual Inspection Report")
    y -= 18
    c.setFont("Helvetica", 9)
    c.drawString(
        40,
        y,
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()} | Records: {len(items)}",
    )
    y -= 24

    for it in items:
        if y < 90:
            c.showPage()
            y = h - 48
        c.setFont("Helvetica-Bold", 9)
        c.drawString(
            40,
            y,
            f"{it['id']}  |  {it['category']}  |  Verdict: {it['verdict']} (AI: {it['ai_verdict']})  |  Score: {it['score']:.3f}",
        )
        y -= 13
        c.setFont("Helvetica", 8)
        c.drawString(
            48,
            y,
            f"Reasons: {', '.join(it['reason_codes']) or '—'} | Latency: {it['latency_ms']} ms | Operator: {it['operator']}",
        )
        y -= 16

    c.save()
    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=hss-iad-inspection-report.pdf"},
    )


@app.get("/api/system-health")
def system_health() -> dict[str, Any]:
    eng = get_engine()
    infos = eng.registry.list_models()
    loaded = sum(1 for i in infos if i.loaded)
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(ROOT_DIR))
    return {
        "status": "OK",
        "subsystems": [
            {"name": "FastAPI Inspection Engine", "status": "OK", "detail": "Online"},
            {
                "name": "Model Registry (models/)",
                "status": "OK" if loaded > 0 else "WARN",
                "detail": f"{loaded} trained ML weights loaded (geometry active for castings)",
            },
            {
                "name": "Database Persistence",
                "status": "OK",
                "detail": "SQLAlchemy active",
            },
            {
                "name": "HSS-IAD Dataset",
                "status": "OK" if DATASET_ROOT.is_dir() else "WARN",
                "detail": DATASET_ROOT.as_posix(),
            },
        ],
        "resources": [
            {"name": "CPU Usage", "value": round(psutil.cpu_percent(interval=0.1), 1), "unit": "%"},
            {"name": "Memory Used", "value": round(vm.percent, 1), "unit": "%"},
            {"name": "Disk Used", "value": round(disk.percent, 1), "unit": "%"},
        ],
    }


@app.get("/api/storage/{rel_path:path}")
def serve_storage_file(rel_path: str) -> FileResponse:
    target = (STORAGE_DIR / rel_path).resolve()
    if not target.is_file() or STORAGE_DIR.resolve() not in target.parents:
        raise HTTPException(status_code=404, detail="Stored artifact not found")
    return FileResponse(target)
