from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.auth import get_current_user, get_optional_current_user
from app.database import get_db
from app.models.user import User


DBSession = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]
OptionalCurrentUser = Annotated[User | None, Depends(get_optional_current_user)]

__all__ = ["DBSession", "CurrentUser", "OptionalCurrentUser"]
