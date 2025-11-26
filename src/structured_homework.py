import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()
MODEL = os.getenv("OPENAI_API_MODEL")

llm = ChatOpenAI(model=MODEL)

# Определяем схему данных
class WeatherInfo(BaseModel):
    city: str = Field(..., description="Город")
    temperature: float = Field(..., description="Температура, в Цельсиях")
    condition: str = Field(..., description="Дополнительно о погоде")

# Создаём парсер
output_parser = PydanticOutputParser(pydantic_object=WeatherInfo)
format_instructions = output_parser.get_format_instructions()

# Шаблон промпта
prompt = PromptTemplate(
    template=(
        "Ответь на вопрос о погоде сейчас в требуемом формате.\n"
        "{format_instructions}\n"
        "Вопрос: {city}\nОтвет:"
    ),
    input_variables=["city"],
    partial_variables={"format_instructions": format_instructions},
)

# цепочка
chain = prompt | llm | output_parser

# Запуск
result = chain.invoke({"city": "Москва"})
print(result.model_dump_json())

