from typing import Annotated

from fastapi import APIRouter, Query, status

from app.dependencies import CurrentUser, DBSession
from app.schemas.order import OrderDetailResponse, OrderResponse
from app.services.order_service import (
    cancel_user_order,
    checkout_cart,
    get_user_order_by_id,
    get_user_orders,
)


router = APIRouter(
    prefix="/api/orders",
    tags=["Orders"]
)


@router.post(
    "/checkout",
    response_model=OrderDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
def checkout(
    db: DBSession,
    current_user: CurrentUser,
    expected_total: Annotated[int | None, Query(ge=0)] = None,
):
    return checkout_cart(
        db=db,
        current_user=current_user,
        expected_total=expected_total,
    )


@router.get(
    "/",
    response_model=list[OrderResponse],
)
def list_orders(
    db: DBSession,
    current_user: CurrentUser,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
):
    return get_user_orders(
        db=db,
        current_user=current_user,
        skip=skip,
        limit=limit,
    )


@router.get(
    "/{order_id}",
    response_model=OrderDetailResponse,
)
def get_order_details(
    order_id: int,
    db: DBSession,
    current_user: CurrentUser,
):
    return get_user_order_by_id(
        db=db,
        current_user=current_user,
        order_id=order_id,
    )


@router.patch(
    "/{order_id}/cancel",
    response_model=OrderDetailResponse,
)
def cancel_order(
    order_id: int,
    db: DBSession,
    current_user: CurrentUser,
):
    return cancel_user_order(
        db=db,
        current_user=current_user,
        order_id=order_id,
    )
