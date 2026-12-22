from typing import Annotated

from fastapi import APIRouter, Query

from app.dependencies import CurrentUser, DBSession
from app.schemas.dish import DietType, DishSearchResponse
from app.services.search import search_dishes


router = APIRouter(
    prefix="/api/dishes",
    tags=["Dishes"],
)


@router.get("/search", response_model=DishSearchResponse)
def search_dishes_endpoint(
    db: DBSession,
    current_user: CurrentUser,
    query: str | None = None,
    city: str | None = None,
    restaurant_id: str | None = None,
    max_price: Annotated[int | None, Query(ge=0)] = None,
    spice_min: Annotated[int | None, Query(ge=0, le=5)] = None,
    spice_max: Annotated[int | None, Query(ge=0, le=5)] = None,
    max_prep_minutes: Annotated[int | None, Query(ge=1)] = None,
    diet: DietType | None = None,
    exclude_allergens: Annotated[list[str] | None, Query()] = None,
    only_open: bool = True,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
):
    return search_dishes(
        db=db,
        current_user=current_user,
        query=query,
        city=city,
        restaurant_id=restaurant_id,
        max_price=max_price,
        spice_min=spice_min,
        spice_max=spice_max,
        max_prep_minutes=max_prep_minutes,
        diet=diet,
        exclude_allergens=exclude_allergens,
        only_open=only_open,
        limit=limit,
    )
