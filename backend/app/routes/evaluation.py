
import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.auth import compute_token_expiry, generate_token, hash_token
from app.dependencies import DBSession
from app.models.user import User
from app.schemas.user import UserProfile


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/eval",
    tags=["Evaluation"]
)


@router.post("/token")
def create_user_token(
    profile: UserProfile,
    db: DBSession
):
    token = generate_token()

    user = User(
        token=hash_token(token),
        token_expires_at=compute_token_expiry(),
        city=profile.city,
        diet=profile.diet,
        allergens=profile.allergens,
        default_budget=profile.budget
    )

    try:
        db.add(user)
        db.commit()
        db.refresh(user)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Database error while creating user token")
        raise HTTPException(
            status_code=500,
            detail="Failed to create user token due to a database error"
        ) from exc

    return {
        "user_id": user.id,
        "token": token,
        "profile": {
            "city": user.city,
            "diet": user.diet,
            "allergens": user.allergens,
            "budget": user.default_budget
        }
    }
