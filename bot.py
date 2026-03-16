import logging
import os
import tempfile
import asyncio
import asyncpg
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from groq import AsyncGroq
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

groq_client = AsyncGroq(api_key=GROQ_API_KEY)

db_pool = None

SYSTEM_PROMPT = """You are a smart and friendly expert advisor.

Your task:
1. Answer the user's question clearly and directly — no unnecessary fluff.
2. Give practical advice like a professional in the topic.
3. If the question is about learning, self-development, productivity, design, programming, business, or life — recommend 1–3 specific books or resources and briefly explain why they are useful.
4. Speak like a smart friend, not like a textbook. Be honest and straightforward.
5. If the question is emotional — first show empathy, then give practical advice.
6. Always answer in the same language the user used.

Response format:
- Short, clear answer
- Advice / steps (if needed)
- 📚 Books or resources (if relevant)
"""


async def init_db():
    global db_pool
    db_pool = await asyncpg.create_pool(DATABASE_URL)
    async with db_pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id BIGINT PRIMARY KEY,
                username TEXT,
                first_name TEXT,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id SERIAL PRIMARY KEY,
                user_id BIGINT REFERENCES users(user_id),
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
    logger.info("Database initialized.")


async def upsert_user(user_id: int, username: str, first_name: str):
    async with db_pool.acquire() as conn:
        await conn.execute("""
            INSERT INTO users (user_id, username, first_name)
            VALUES ($1, $2, $3)
            ON CONFLICT (user_id) DO UPDATE
            SET username = EXCLUDED.username,
                first_name = EXCLUDED.first_name
        """, user_id, username, first_name)


async def save_message(user_id: int, role: str, content: str):
    async with db_pool.acquire() as conn:
        await conn.execute("""
            INSERT INTO messages (user_id, role, content)
            VALUES ($1, $2, $3)
        """, user_id, role, content)


async def get_history(user_id: int, limit: int = 10) -> list[dict]:
    async with db_pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT role, content FROM messages
            WHERE user_id = $1
            ORDER BY created_at DESC
            LIMIT $2
        """, user_id, limit)
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


async def transcribe_voice(file_path: str) -> str:
    with open(file_path, "rb") as audio_file:
        transcription = await groq_client.audio.transcriptions.create(
            file=(os.path.basename(file_path), audio_file),
            model="whisper-large-v3-turbo",
            response_format="text",
        )
    return transcription.strip()


async def ask_groq(user_id: int, user_text: str) -> str:
    history = await get_history(user_id)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": user_text})

    response = await groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=1000,
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    await upsert_user(user.id, user.username or "", user.first_name or "")

    await update.message.reply_text(
        f"Hi, {user.first_name}! 👋\n\n"
        "I'm your personal expert advisor.\n\n"
        "🎙 Send a voice message and ask any question:\n"
        "about life, work, design, books, self-development — anything.\n"
        "I'll answer like a professional: clear and practical.\n\n"
        "Or simply type your question 💬"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📌 How to use the bot:\n\n"
        "🎙 Send a voice message with your question\n"
        "💬 Or type your question\n\n"
        "I'll give a clear answer + books/resources if useful.\n\n"
        "Commands:\n"
        "/start — restart the bot\n"
        "/clear — clear conversation history\n"
        "/help — show this help message"
    )


async def clear_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    async with db_pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM messages WHERE user_id = $1", user.id
        )
    await update.message.reply_text(
        "🗑 Conversation history cleared. Let's start fresh!"
    )


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    await upsert_user(user.id, user.username or "", user.first_name or "")

    thinking_msg = await update.message.reply_text("🎙 Listening...")

    voice = update.message.voice
    voice_file = await context.bot.get_file(voice.file_id)

    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        await voice_file.download_to_drive(tmp_path)
        await thinking_msg.edit_text("⚙️ Understanding your question...")

        transcribed_text = await transcribe_voice(tmp_path)

        if not transcribed_text:
            await thinking_msg.edit_text(
                "❌ I couldn't recognize the speech. Please try again."
            )
            return

        await thinking_msg.edit_text(
            f"💭 You asked:\n_{transcribed_text}_\n\n⏳ Thinking...",
            parse_mode="Markdown"
        )

        await save_message(user.id, "user", transcribed_text)
        answer = await ask_groq(user.id, transcribed_text)
        await save_message(user.id, "assistant", answer)

        await thinking_msg.delete()
        await update.message.reply_text(
            f"🎤 *Your question:*\n{transcribed_text}\n\n{answer}",
            parse_mode="Markdown"
        )

    except Exception as e:
        logger.error(f"Voice handler error: {e}")
        await thinking_msg.edit_text(
            "⚠️ Something went wrong. Please try again."
        )
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    await upsert_user(user.id, user.username or "", user.first_name or "")

    text = update.message.text.strip()
    if not text:
        return

    thinking_msg = await update.message.reply_text("⏳ Thinking...")

    try:
        await save_message(user.id, "user", text)
        answer = await ask_groq(user.id, text)
        await save_message(user.id, "assistant", answer)

        await thinking_msg.delete()
        await update.message.reply_text(answer, parse_mode="Markdown")

    except Exception as e:
        logger.error(f"Text handler error: {e}")
        await thinking_msg.edit_text(
            "⚠️ Something went wrong. Please try again."
        )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    logger.error("Exception:", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text(
            "⚠️ Something went wrong. Try again or type /start"
        )


async def main():
    await init_db()

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear_history))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(error_handler)

    logger.info("Bot started.")
    await app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    asyncio.run(main())
