
from app.database import SessionLocal
from app.models.restaurant import Restaurant
from app.models.dish import Dish


db = SessionLocal()
from app.models.cart import CartItem

print("Cart items:", db.query(CartItem).count())
try:
    # Count records
    restaurant_count = db.query(Restaurant).count()
    dish_count = db.query(Dish).count()

    print("DATABASE VERIFICATION")
    print("--------------------")
    print("Total restaurants:", restaurant_count)
    print("Total dishes:", dish_count)

    # Fetch one restaurant
    restaurant = db.query(Restaurant).first()

    print("\nSAMPLE RESTAURANT")
    print("Name:", restaurant.name)
    print("City:", restaurant.city)
    print("Cuisine:", restaurant.cuisine)

    # Fetch one dish
    dish = db.query(Dish).first()

    print("\nSAMPLE DISH")
    print("Name:", dish.name)
    print("Restaurant ID:", dish.restaurant_id)
    print("Diet:", dish.veg_type)
    print("Allergens:", dish.allergens)
    print("Price:", dish.price)

finally:
    db.close()
