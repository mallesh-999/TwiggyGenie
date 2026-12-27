from app.database import Base, engine
from app.models.user import User
# Import models so SQLAlchemy registers them
from app.models.restaurant import Restaurant
from app.models.dish import Dish
from app.models.cart import CartItem
from app.models.order import Order, OrderItem
from app.models.agent_session import AgentSession
Base.metadata.create_all(bind=engine)

print("All database tables created successfully!")