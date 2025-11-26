import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()
MODEL = os.getenv("OPENAI_API_MODEL", "gpt-5")

llm = ChatOpenAI(model=MODEL)

class Profile(BaseModel):
    name: str = Field(description="Имя пользователя")
    age: int = Field(description="Возраст в годах")
    favorites: list[str] = Field(description="Любимые фильмы")

structured_llm = llm.with_structured_output(Profile)

result = structured_llm.invoke("Создай профиль русского пользователя средних лет")
print(type(result))   # <class '__main__.Profile'>
print(result.name)    # Алексей Петрович
print(result.age)     # 45
print(result.favorites) # ['Брат', 'Брат 2', 'Иван Васильевич меняет профессию']