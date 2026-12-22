from sqlalchemy import Column, ForeignKey, Integer, String, UniqueConstraint
from app.database import Base


class CartItem(Base):
    __tablename__ = "cart_items"
    __table_args__ = (
        UniqueConstraint("user_id", "dish_id", name="uq_cart_user_dish"),
    )

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    restaurant_id = Column(
        String,
        ForeignKey("restaurants.id"),
        nullable=False
    )

    dish_id = Column(
        String,
        ForeignKey("dishes.id"),
        nullable=False
    )

    quantity = Column(Integer, default=1, nullable=False)