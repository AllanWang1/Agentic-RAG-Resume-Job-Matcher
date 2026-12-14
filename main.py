from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()

from api.routes import router

app = FastAPI(title="Document RAG")
# Register the API endpoints
app.include_router(router)
