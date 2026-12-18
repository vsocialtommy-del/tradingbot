"""One-off Telegram login for Fendi mode: ``python -m bot.fendi.login``
(fendi_login.bat). Tommy types his phone number and Telegram's code himself;
then picks Fendi's group from his chats."""
from __future__ import annotations

import json

from dotenv import load_dotenv

from bot.fendi.telegram import CHAT_FILE, FOLDER, SESSION, api_creds


def main() -> None:
    load_dotenv()
    from telethon import TelegramClient
    api_id, api_hash = api_creds()
    FOLDER.mkdir(parents=True, exist_ok=True)
    client = TelegramClient(str(SESSION), api_id, api_hash)

    async def go() -> None:
        await client.start()            # asks for phone number and the code
        me = await client.get_me()
        print(f"\nLogged in as {me.first_name}.")
        word = input("Type part of Fendi's group name: ").strip().lower()
        found = [d async for d in client.iter_dialogs() if word in (d.name or "").lower()]
        if not found:
            print("No chat with that in its name. Run this again.")
            return
        for i, d in enumerate(found, 1):
            print(f"  {i}. {d.name}")
        pick = found[int(input("Which number? ").strip()) - 1]
        CHAT_FILE.write_text(json.dumps({"id": pick.id, "title": pick.name}))
        print(f"Saved: {pick.name}. You can close this window.")

    with client:
        client.loop.run_until_complete(go())


if __name__ == "__main__":
    main()
