import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate

load_dotenv()
MODEL = os.getenv("OPENAI_API_MODEL", "gpt-5")
llm = ChatOpenAI(model_name=MODEL, temperature=0.3,)

system_message = "Ты – помощник, оценивающий стиль ответа по заданным правилам. \
Критерии: (1) тон ответа – деловой, вежливый; (2) речь от третьего лица, \
избегать местоимения 'я'; (3) нет жаргона, только профессиональные термины. \
Ответь в формате JSON с полями: formality_score (0-10), no_first_person (True/False), comment."

user_message = "Оцени стиль следующего ответа:\n\"\"\"\n{answer_text}\n\"\"\""

prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(system_message),
    HumanMessagePromptTemplate.from_template(user_message)
])

chain = prompt | llm

response = chain.invoke({"answer_text": 'Проделана работа по улучшению бизнес метрик, клиенты остались довольны'})
print(response.content)

# Вывод:
'''
{
  "formality_score": 7,
  "no_first_person": true,
  "comment": "Ответ выдержан в деловом стиле, без использования местоимения «я» и жаргона. Тон достаточно формальный, однако фраза может быть чуть более развернутой для усиления профессионального звучания."
}
'''