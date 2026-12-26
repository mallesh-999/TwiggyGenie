from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.dependencies import CurrentUser, DBSession
from app.models.cart import CartItem
from app.models.dish import Dish
from app.models.restaurant import Restaurant
from app.schemas.cart import (
    CartAddResponse,
    CartRemoveResponse,
    CartResponse,
    CartUpdateResponse,
)
from app.services.search import (
    evaluate_dish_compatibility,
    format_compatibility_rejection_detail,
)


router = APIRouter(
    prefix="/api/cart",
    tags=["Cart"]
)

MAX_CART_QUANTITY = 100


def _ensure_restaurant_open(db: Session, restaurant_id: str) -> None:
    """Verify the restaurant exists and is currently accepting orders."""
    restaurant = db.query(Restaurant).filter(
        Restaurant.id == restaurant_id
    ).first()

    if restaurant is None:
        raise HTTPException(
            status_code=404,
            detail="Restaurant not found"
        )

    if not restaurant.is_open:
        raise HTTPException(
            status_code=400,
            detail="Restaurant is currently closed"
        )


@router.post("/items", response_model=CartAddResponse)
def add_to_cart(
    dish_id: str,
    quantity: Annotated[int, Query(ge=1, le=MAX_CART_QUANTITY)],
    db: DBSession,
    current_user: CurrentUser
):

    dish = db.query(Dish).filter(
        Dish.id == dish_id
    ).first()

    if dish is None:
        raise HTTPException(
            status_code=404,
            detail="Dish not found"
        )

    _ensure_restaurant_open(db, dish.restaurant_id)

    compatibility = evaluate_dish_compatibility(dish, current_user)
    if not compatibility.is_compatible:
        raise HTTPException(
            status_code=400,
            detail=format_compatibility_rejection_detail(compatibility),
        )

    # Enforce single-restaurant carts without altering existing items.
    existing_other_restaurant = db.query(CartItem.id).filter(
        CartItem.user_id == current_user.id,
        CartItem.restaurant_id != dish.restaurant_id
    ).first()

    if existing_other_restaurant is not None:
        raise HTTPException(
            status_code=400,
            detail=(
                "Cannot add items from a different restaurant. "
                "Please clear or check out your current cart first."
            )
        )

    cart_item = db.query(CartItem).filter(
        CartItem.user_id == current_user.id,
        CartItem.dish_id == dish_id
    ).first()

    if cart_item:
        if cart_item.quantity + quantity > MAX_CART_QUANTITY:
            raise HTTPException(
                status_code=400,
                detail=f"Quantity cannot exceed {MAX_CART_QUANTITY}",
            )
        cart_item.quantity += quantity
    else:
        cart_item = CartItem(
            user_id=current_user.id,
            restaurant_id=dish.restaurant_id,
            dish_id=dish_id,
            quantity=quantity
        )
        db.add(cart_item)

    try:
        db.commit()
        db.refresh(cart_item)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Item already exists in cart; please retry"
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to update cart due to a database error"
        ) from exc

    return {
        "message": "Item added to cart successfully",
        "dish": dish.name,
        "quantity": cart_item.quantity
    }
@router.get("/", response_model=CartResponse)
def view_cart(
    db: DBSession,
    current_user: CurrentUser
):
    rows = (
        db.query(CartItem, Dish)
        .join(Dish, CartItem.dish_id == Dish.id)
        .filter(CartItem.user_id == current_user.id)
        .order_by(CartItem.id.asc())
        .all()
    )

    items = []
    total = 0
    restaurant_ids: set[str] = set()

    for cart_item, dish in rows:
        restaurant_ids.add(cart_item.restaurant_id)
        subtotal = dish.price * cart_item.quantity
        total += subtotal

        items.append({
            "dish_id": dish.id,
            "dish_name": dish.name,
            "quantity": cart_item.quantity,
            "unit_price": dish.price,
            "subtotal": subtotal
        })

    if len(restaurant_ids) > 1:
        raise HTTPException(
            status_code=409,
            detail="Cart contains items from multiple restaurants"
        )

    restaurant_id = next(iter(restaurant_ids)) if restaurant_ids else None

    return {
        "user_id": current_user.id,
        "restaurant_id": restaurant_id,
        "items": items,
        "total_items": len(items),
        "total_price": total
    }
@router.delete("/items/{dish_id}", response_model=CartRemoveResponse)
def remove_from_cart(
    dish_id: str,
    db: DBSession,
    current_user: CurrentUser
):
    cart_item = db.query(CartItem).filter(
        CartItem.user_id == current_user.id,
        CartItem.dish_id == dish_id
    ).first()

    if cart_item is None:
        raise HTTPException(
            status_code=404,
            detail="Item not found in cart"
        )

    try:
        db.delete(cart_item)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to remove item from cart due to a database error"
        ) from exc

    return {
        "message": "Item removed from cart successfully",
        "dish_id": dish_id
    }
@router.put("/items/{dish_id}", response_model=CartUpdateResponse)
def update_cart_quantity(
    dish_id: str,
    quantity: Annotated[int, Query(ge=1, le=MAX_CART_QUANTITY)],
    db: DBSession,
    current_user: CurrentUser
):

    cart_item = db.query(CartItem).filter(
        CartItem.user_id == current_user.id,
        CartItem.dish_id == dish_id
    ).first()

    if cart_item is None:
        raise HTTPException(
            status_code=404,
            detail="Item not found in cart"
        )

    _ensure_restaurant_open(db, cart_item.restaurant_id)

    cart_item.quantity = quantity

    try:
        db.commit()
        db.refresh(cart_item)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to update cart due to a database error"
        ) from exc

    return {
        "message": "Cart quantity updated successfully",
        "dish_id": dish_id,
        "quantity": cart_item.quantity
    }