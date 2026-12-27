from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.dependencies import CurrentUser
from app.routes.cart import router as cart_router
from app.routes.chat import router as chat_router
from app.routes.dishes import router as dishes_router
from app.routes.evaluation import router as evaluation_router
from app.routes.orders import router as orders_router
from app.routes.restaurants import router as restaurant_router


app = FastAPI(
    title="Twiggy Genie API",
    description="Food ordering backend for AI assistants",
    version="1.0.0"
)

@app.get("/api/auth/me")
def get_my_profile(
    current_user: CurrentUser
):
    return {
        "user_id": current_user.id,
        "city": current_user.city,
        "diet": current_user.diet,
        "allergens": current_user.allergens,
        "budget": current_user.default_budget
    }
# Register API routers
app.include_router(restaurant_router)
app.include_router(dishes_router)
app.include_router(evaluation_router)
app.include_router(cart_router)
app.include_router(chat_router)
app.include_router(orders_router)

FRONTEND_INDEX_PATH = Path(__file__).resolve().parents[2] / "frontend" / "index.html"


@app.get("/demo", include_in_schema=True)
def demo_ui():
    return FileResponse(FRONTEND_INDEX_PATH, media_type="text/html")


@app.get("/")
def home():
    return {"message": "Welcome to Twiggy Genie API!"}
