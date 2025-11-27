import os
from dotenv import load_dotenv
import yaml

from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI


def get_prompt(data, prompt_name, version=None):
    current = data[prompt_name]["current"]
    if not version:
        version = current
    return data[prompt_name]["versions"].get(version)


with open("embeddings.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

load_dotenv()
MODEL = os.getenv("OPENAI_API_MODEL")
llm = ChatOpenAI(model=MODEL, temperature=0)

# Локальные эмбеддинги без OpenAI
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


example_prompt = PromptTemplate.from_template("Вопрос: {question}\nОтвет: {answer}")
examples = get_prompt(data, "embeddings").get("examples", [])

# Создание ExampleSelector (динамический выбор k ближайших примеров)
example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples,
    embeddings=embeddings,
    vectorstore_cls=Chroma,
    k=3  # выбираем 3 ближайших примера
)

# Few-shot шаблон с динамическим ExampleSelector
prompt = FewShotPromptTemplate(
    example_selector=example_selector,
    example_prompt=example_prompt,
    prefix="Отвечай на вопросы кратко с примером кода, как в примерах:",
    suffix="Вопрос: {question}\nОтвет:",
    input_variables=["question"]
)

# Новый запрос — ExampleSelector выберет ближайший пример по смыслу
question = "Зачем в python GIL?"
formatted_prompt = prompt.format(question=question)
response = llm.invoke(formatted_prompt)

print(response.content)