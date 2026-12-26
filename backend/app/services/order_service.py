from collections import defaultdict

from fastapi import HTTPException, status
from sqlalchemy import and_, or_
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload

from app.models.cart import CartItem
from app.models.dish import Dish
from app.models.order import Order, OrderItem, OrderStatus
from app.models.restaurant import Restaurant
from app.models.user import User
from app.services.search import evaluate_dish_compatibility


# Operational status lifecycle (enforced for all status changes).
ALLOWED_STATUS_TRANSITIONS: dict[OrderStatus, frozenset[OrderStatus]] = {
    OrderStatus.PENDING: frozenset({
        OrderStatus.CONFIRMED,
        OrderStatus.CANCELLED,
    }),
    OrderStatus.CONFIRMED: frozenset({
        OrderStatus.PREPARING,
        OrderStatus.CANCELLED,
    }),
    OrderStatus.PREPARING: frozenset({
        OrderStatus.OUT_FOR_DELIVERY,
    }),
    OrderStatus.OUT_FOR_DELIVERY: frozenset({
        OrderStatus.DELIVERED,
    }),
    OrderStatus.DELIVERED: frozenset(),
    OrderStatus.CANCELLED: frozenset(),
}

# Customer self-service cancellation is restricted to pending orders.
CUSTOMER_CANCELLABLE_STATUSES: frozenset[OrderStatus] = frozenset({
    OrderStatus.PENDING,
})


def checkout_cart(
    db: Session,
    current_user: User,
    *,
    expected_total: int | None = None,
) -> Order:
    """Create an order from the user's cart and clear the cart atomically."""
    # Re-read the authenticated user's stored profile inside the transaction so
    # checkout always enforces current dietary and allergen restrictions.
    user = (
        db.query(User)
        .filter(User.id == current_user.id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    cart_items = (
        db.query(CartItem)
        .filter(CartItem.user_id == user.id)
        .populate_existing()
        .with_for_update()
        .all()
    )

    if not cart_items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cart is empty",
        )

    for cart_item in cart_items:
        if cart_item.quantity <= 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cart contains an item with invalid quantity",
            )

    restaurant_ids = {item.restaurant_id for item in cart_items}
    if len(restaurant_ids) > 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Cart contains items from multiple restaurants. "
                "Orders must be from a single restaurant."
            ),
        )

    restaurant_id = next(iter(restaurant_ids))

    restaurant = (
        db.query(Restaurant)
        .filter(Restaurant.id == restaurant_id)
        .first()
    )
    if restaurant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Restaurant not found",
        )

    if not restaurant.is_open:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Restaurant is currently closed",
        )

    # Aggregate quantities per dish to guarantee one OrderItem per dish.
    quantity_by_dish: dict[str, int] = defaultdict(int)
    for cart_item in cart_items:
        quantity_by_dish[cart_item.dish_id] += cart_item.quantity

    dishes = (
        db.query(Dish)
        .filter(Dish.id.in_(quantity_by_dish.keys()))
        .populate_existing()
        .all()
    )
    dishes_by_id = {dish.id: dish for dish in dishes}

    order_items: list[OrderItem] = []
    incompatible_items: list[dict[str, object]] = []
    total_price = 0

    for dish_id, quantity in quantity_by_dish.items():
        dish = dishes_by_id.get(dish_id)
        if dish is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dish '{dish_id}' not found",
            )

        if dish.restaurant_id != restaurant_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Dish '{dish_id}' does not belong to "
                    f"restaurant '{restaurant_id}'"
                ),
            )

        compatibility = evaluate_dish_compatibility(dish, user)
        if not compatibility.is_compatible:
            incompatible_items.append({
                "dish_id": dish.id,
                "dish_name": dish.name,
                "diet_compatible": compatibility.diet_compatible,
                "allergen_compatible": compatibility.allergen_compatible,
                "allergen_metadata_status": compatibility.allergen_metadata_status,
                "conflicting_allergens": compatibility.conflicting_allergens,
                "reasons": compatibility.reasons,
            })
            continue

        unit_price = dish.price
        if unit_price is None or unit_price < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Dish '{dish_id}' has invalid pricing metadata",
            )

        subtotal = unit_price * quantity
        total_price += subtotal

        order_items.append(
            OrderItem(
                dish_id=dish.id,
                dish_name=dish.name,
                unit_price=unit_price,
                quantity=quantity,
                subtotal=subtotal,
            )
        )

    if incompatible_items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": (
                    "Checkout rejected: one or more cart items are incompatible "
                    "with your dietary or allergen restrictions"
                ),
                "incompatible_items": incompatible_items,
            },
        )

    if expected_total is not None and total_price != expected_total:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Cart total has changed since confirmation; "
                "please review and confirm again"
            ),
        )

    validated_predicates = [
        and_(
            CartItem.id == item.id,
            CartItem.dish_id == item.dish_id,
            CartItem.restaurant_id == item.restaurant_id,
            CartItem.quantity == item.quantity,
        )
        for item in cart_items
    ]

    try:
        order = Order(
            user_id=user.id,
            restaurant_id=restaurant_id,
            total_price=total_price,
            status=OrderStatus.PENDING,
            items=order_items,
        )
        db.add(order)
        db.flush()

        # Verify the exact validated cart snapshot is still intact when clearing.
        deleted_rows = (
            db.query(CartItem)
            .filter(CartItem.user_id == user.id, or_(*validated_predicates))
            .delete(synchronize_session=False)
        )
        remaining_row = (
            db.query(CartItem.id)
            .filter(CartItem.user_id == user.id)
            .first()
        )
        if deleted_rows != len(cart_items) or remaining_row is not None:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cart changed during checkout; please review and retry",
            )

        db.commit()
        db.refresh(order, attribute_names=["id", "created_at", "status", "items"])
        return order
    except HTTPException:
        db.rollback()
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create order due to a database error",
        ) from exc
    except Exception:
        db.rollback()
        raise


def get_user_orders(
    db: Session,
    current_user: User,
    skip: int = 0,
    limit: int = 20,
) -> list[Order]:
    """Retrieve order summaries for the authenticated user, newest first."""
    return (
        db.query(Order)
        .filter(Order.user_id == current_user.id)
        .order_by(Order.created_at.desc(), Order.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


def get_user_order_by_id(
    db: Session,
    current_user: User,
    order_id: int,
) -> Order:
    """Retrieve a single order with its items if owned by the current user."""
    order = (
        db.query(Order)
        .options(joinedload(Order.items))
        .filter(
            Order.id == order_id,
            Order.user_id == current_user.id,
        )
        .first()
    )

    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Order not found",
        )

    return order


def _transition_order_status(
    db: Session,
    order: Order,
    new_status: OrderStatus,
) -> Order:
    """Validate and atomically apply a controlled order status transition."""
    current_status = order.status
    allowed_next = ALLOWED_STATUS_TRANSITIONS.get(current_status, frozenset())

    if new_status not in allowed_next:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Cannot transition order from '{current_status.value}' "
                f"to '{new_status.value}'"
            ),
        )

    try:
        updated_rows = (
            db.query(Order)
            .filter(
                Order.id == order.id,
                Order.status == current_status,
            )
            .update(
                {Order.status: new_status},
                synchronize_session=False,
            )
        )

        if updated_rows == 0:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Order status changed concurrently; please retry",
            )

        db.commit()
        refreshed = (
            db.query(Order)
            .options(joinedload(Order.items))
            .filter(Order.id == order.id)
            .first()
        )
        return refreshed
    except HTTPException:
        db.rollback()
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update order status due to a database error",
        ) from exc
    except Exception:
        db.rollback()
        raise


def cancel_user_order(
    db: Session,
    current_user: User,
    order_id: int,
) -> Order:
    """Cancel a pending order owned by the authenticated customer."""
    order = get_user_order_by_id(
        db=db,
        current_user=current_user,
        order_id=order_id,
    )

    if order.status not in CUSTOMER_CANCELLABLE_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Order cannot be cancelled while in "
                f"'{order.status.value}' status"
            ),
        )

    return _transition_order_status(
        db=db,
        order=order,
        new_status=OrderStatus.CANCELLED,
    )


def update_order_status(
    db: Session,
    order_id: int,
    new_status: OrderStatus,
) -> Order:
    """Operational service for advancing or cancelling an order by ID.

    Intentionally NOT exposed as a public/customer HTTP endpoint until
    role-based authorization (e.g., admin or restaurant-owner roles) exists.
    """
    order = (
        db.query(Order)
        .options(joinedload(Order.items))
        .filter(Order.id == order_id)
        .first()
    )

    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Order not found",
        )

    return _transition_order_status(
        db=db,
        order=order,
        new_status=new_status,
    )
