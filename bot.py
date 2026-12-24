
import os
import asyncio

from dotenv import load_dotenv
from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart

from rag import search, build_index
from generator import generate_answer

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not TOKEN:
    raise ValueError("Не найден TELEGRAM_BOT_TOKEN в файле .env")

bot = Bot(token=TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def start(msg: types.Message):
    await msg.answer(
        "Привет! Я бот для поиска информации "
        "в учебных документах. Задай свой вопрос."
    )


@dp.message()
async def handle(msg: types.Message):
    query = msg.text

    if not query or not query.strip():
        await msg.answer("Пожалуйста, отправь текстовый вопрос.")
        return

    try:
        results = await asyncio.to_thread(search, query, top_k=2)

        if not results:
            await msg.answer("В документах ответа нет.")
            return

        answer = await asyncio.to_thread(
            generate_answer, query, results
        )

        await msg.answer(answer)

    except Exception as error:
        print(f"Ошибка при обработке вопроса: {error}")
        await msg.answer(
            "Произошла ошибка при обработке вопроса. Попробуй позже."
        )


async def main():
    await asyncio.to_thread(build_index)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
