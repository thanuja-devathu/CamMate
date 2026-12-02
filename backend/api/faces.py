"""Authenticated face enrollment and post-activation history APIs."""

from datetime import datetime
from uuid import UUID

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile

from core.auth import JWTAuthenticator, Principal, UserRole
from repositories.postgres_faces import FaceRepositoryError, PostgresFaceRepository
from services.faces.models import FaceEnrollmentError, FaceRecognitionError
from services.faces.service import FaceRecognitionService

MAX_ENROLLMENT_BYTES = 15 * 1024 * 1024


def create_faces_router(
    face_service: FaceRecognitionService,
    face_repository: PostgresFaceRepository,
    authenticator: JWTAuthenticator,
) -> APIRouter:
    router = APIRouter()
    require_admin = authenticator.require_role(UserRole.ADMIN)

    @router.post("/faces/enroll", status_code=201)
    async def enroll_face(
        person_name: str = Form(..., min_length=1, max_length=160),
        consent_confirmed: bool = Form(...),
        camera_id: UUID | None = Form(default=None),
        image: UploadFile = File(...),
        principal: Principal = Depends(require_admin),
    ):
        frame = await _decode_upload(image)
        try:
            profile = await face_service.enroll(
                frame,
                person_name,
                consent_confirmed,
                principal.subject,
                camera_id,
            )
        except FaceEnrollmentError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except FaceRecognitionError as error:
            raise HTTPException(status_code=503, detail="Face model is unavailable") from error
        except FaceRepositoryError as error:
            raise HTTPException(status_code=503, detail="Face storage is unavailable") from error
        return _face_item(profile)

    @router.get("/faces")
    async def list_faces(
        camera_id: UUID | None = None,
        principal: Principal = Depends(require_admin),
    ):
        try:
            profiles = await face_service.list_faces(camera_id)
        except FaceRepositoryError as error:
            raise HTTPException(status_code=503, detail="Face storage is unavailable") from error
        return {"items": [_face_item(profile) for profile in profiles]}

    @router.get("/faces/history")
    async def face_history(
        camera_id: UUID | None = None,
        face_id: UUID | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        page: int = Query(1, ge=1, le=1_000_000),
        size: int = Query(100, ge=1, le=1000),
        principal: Principal = Depends(require_admin),
    ):
        try:
            items = await face_repository.query_history(
                camera_id=camera_id,
                face_id=face_id,
                start_time=start_time,
                end_time=end_time,
                limit=size,
                offset=(page - 1) * size,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except FaceRepositoryError as error:
            raise HTTPException(status_code=503, detail="Face history is unavailable") from error
        return {"items": [item.to_api() for item in items], "page": page, "size": size}

    @router.delete("/faces/{face_id}")
    async def delete_face(face_id: UUID, principal: Principal = Depends(require_admin)):
        try:
            deleted = await face_service.delete_face(face_id)
        except FaceRepositoryError as error:
            raise HTTPException(status_code=503, detail="Face storage is unavailable") from error
        if not deleted:
            raise HTTPException(status_code=404, detail="Face enrollment not found")
        return {"deleted": True, "face_id": str(face_id)}

    return router


async def _decode_upload(image: UploadFile) -> np.ndarray:
    raw = await image.read(MAX_ENROLLMENT_BYTES + 1)
    if len(raw) > MAX_ENROLLMENT_BYTES:
        raise HTTPException(status_code=413, detail="Enrollment image exceeds the 15 MB limit")
    if not raw:
        raise HTTPException(status_code=400, detail="Enrollment image is empty")
    try:
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise HTTPException(status_code=400, detail="Enrollment upload is not a valid image") from error
    if frame is None:
        raise HTTPException(status_code=400, detail="Enrollment upload is not a valid image")
    return frame


def _face_item(profile) -> dict:
    return {
        "face_id": str(profile.face_id),
        "camera_id": str(profile.camera_id) if profile.camera_id else None,
        "person_name": profile.person_name,
        "embedding_model": profile.embedding_model,
        "model_version": profile.model_version,
        "created_at": profile.created_at.isoformat().replace("+00:00", "Z"),
    }
