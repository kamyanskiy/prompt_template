from dotenv import load_dotenv
import logging
import os

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, SystemMessagePromptTemplate, \
    HumanMessagePromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI


load_dotenv()

# Настраиваем логирование
logging.basicConfig(
    filename="logs/chat_session.log", level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
    encoding="utf-8"
)


class СliBot:
    def __init__(self, model_name, system_prompt=None):
        
        self.chat_model = ChatOpenAI(
            model=model_name,
            temperature=0,
            timeout=15
        )

        # Создаём Хранилище истории
        self.store = {}

        template_str = "{question}"

        # Создаем шаблон промпта
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(system_prompt),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template(template_str),
        ])

        # Создаём цепочку
        self.chain = self.prompt | self.chat_model

        # Создаём цепочку с историей
        self.chain_with_history = RunnableWithMessageHistory(
            self.chain,
            self.get_session_history,
            input_messages_key="question",
            history_messages_key="history",
        )


    # Метод для получения истории по session_id
    def get_session_history(self, session_id: str):
        if session_id not in self.store:
            self.store[session_id] = InMemoryChatMessageHistory()
        return self.store[session_id]

    def __call__(self, session_id):
        print(
            "Чат-бот для составления персонализированного плана тренировок! Можете задавать вопросы. "
            "\n - Для выхода введите 'выход'.\n - Для очистки контекста введите 'сброс'.\n")
        logging.info("=== New session ===")
        age = input("Сколько вам лет?: ").strip()
        skill = input("Сколько лет опыта должно быть у вашего тренера?:").strip()
        kind = input("Какой вид спорта предпочитаете?: ").strip()
        while True:
            try:
                user_text = input("Задавайте вопрос: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nБот: Завершение работы.")
                break
            if not user_text:
                continue

            logging.info(f"User: {user_text}")
            msg = user_text.lower()
            if msg in ("выход", "стоп", "конец"):
                print("Бот: До свидания!")
                logging.info("Пользователь завершил сессию. Сессия окончена.")
                break
            if msg == "сброс":
                if session_id in self.store:
                    del self.store[session_id]
                print("Бот: Контекст диалога очищен.")
                logging.info("Пользователь сбросил контекст.")
                continue

            try:
                response = self.chain_with_history.invoke(
                    {"question": user_text, "kind": kind, "skill": skill, "age": age},
                    {"configurable": {"session_id": session_id}}
                )
            except Exception as e:
                # Логируем и выводим ошибку, продолжаем чат
                logging.error(f"[error] {e}")
                print(f"[Ошибка] {e}")
                continue

            # Форматируем и выводим ответ
            bot_reply = response.content.strip()
            logging.info("Bot: %s.", bot_reply)
            print(f"Бот: {bot_reply}")


if __name__ == "__main__":
    model = os.getenv("OPENAI_API_MODEL", "x-ai/grok-4.1-fast:free")
    system_prompt = ("Ты – тренер по виду спорта {kind} с {skill} летним стажем. Спроси нет ли у него проблем со здоровьем, "
                     "учитывай это в ответе. Учитывай что человеку {age} лет."
                     "> - Оформи ответ в виде Маркдаун-таблицы (Упражнение | Время | Польза)."
                     "> - Исключи упражнения с прыжками если у человека проблемы со спиной."
                     "> - Добавь краткое напутствие в конце."
                     "Ты всегда дружелюбен и вежлив. Отвечай подробно и по существу.")

    bot = СliBot(
        model_name=model,
        system_prompt=system_prompt,
    )
    bot("user_123")
