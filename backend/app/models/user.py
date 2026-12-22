
from sqlalchemy import Column, DateTime, Integer, JSON, String
from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)

    # Stores the SHA-256 hex digest of the bearer token (never the raw token).
    token = Column(String, unique=True, index=True, nullable=False)

    token_expires_at = Column(DateTime(timezone=True), nullable=True)

    city = Column(String, nullable=False)

    address = Column(String, nullable=True)

    diet = Column(String, nullable=False)

    allergens = Column(JSON, default=list)

    default_budget = Column(Integer, default=500)
