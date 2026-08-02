from pydantic import BaseModel

class ProductInput(BaseModel):
    name: str
    category: str | None = None

class ChatMessage(BaseModel):
    message: str
