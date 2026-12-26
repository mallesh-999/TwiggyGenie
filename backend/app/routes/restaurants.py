
from fastapi import APIRouter, HTTPException

from app.dependencies import DBSession, OptionalCurrentUser
from app.models.restaurant import Restaurant
from app.models.dish import Dish
from app.schemas.restaurant import (
    DishResponse,
    RestaurantMenuResponse,
    RestaurantResponse,
)
from app.services.search import evaluate_dish_compatibility


router = APIRouter(
    prefix="/api/restaurants",
    tags=["Restaurants"]
)


@router.get("/", response_model=list[RestaurantResponse])
def search_restaurants(
    db: DBSession,
    city: str | None = None,
    cuisine: str | None = None,
    is_open: bool | None = None
):
    query = db.query(Restaurant)

    # Filter restaurants by city
    if city:
        query = query.filter(
            Restaurant.city.ilike(f"%{city}%")
        )

    # Filter restaurants by cuisine
    if cuisine:
        query = query.filter(
            Restaurant.cuisine.ilike(f"%{cuisine}%")
        )

    # Filter restaurants by availability
    if is_open is not None:
        query = query.filter(
            Restaurant.is_open == is_open
        )

    return query.all()


@router.get("/{restaurant_id}/menu", response_model=RestaurantMenuResponse)
def get_restaurant_menu(
    restaurant_id: str,
    db: DBSession,
    current_user: OptionalCurrentUser,
):
    # Check whether the restaurant exists
    restaurant = db.query(Restaurant).filter(
        Restaurant.id == restaurant_id
    ).first()

    if restaurant is None:
        raise HTTPException(
            status_code=404,
            detail="Restaurant not found"
        )

    # Retrieve dishes belonging to this restaurant
    dishes = db.query(Dish).filter(
        Dish.restaurant_id == restaurant_id
    ).all()

    menu: list[DishResponse] = []
    for dish in dishes:
        item = DishResponse.model_validate(dish)
        if current_user is not None:
            item.compatibility = evaluate_dish_compatibility(dish, current_user)
        menu.append(item)

    return {
        "restaurant_id": restaurant.id,
        "restaurant_name": restaurant.name,
        "total_dishes": len(menu),
        "menu": menu
    }
