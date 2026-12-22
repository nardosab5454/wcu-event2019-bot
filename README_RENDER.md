# Deploy on Render (Free)

This project uses Telegram webhooks for Render's HTTP web-service runtime.

## Render settings
- Runtime: Python 3
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn bot:app --host 0.0.0.0 --port $PORT`
- Health check path: `/health`

## Environment variables
Set these in Render → your service → Environment:
- `BOT_TOKEN`: your BotFather token (keep private)
- `PRIVATE_GROUP_ID`: numeric ID of your private group
- `WEBHOOK_URL`: full Render URL, e.g. `https://telegram-poster-bot.onrender.com` (no trailing slash)
- `WEBHOOK_SECRET`: a random string containing only letters, numbers, `_` or `-`
- `TEMPLATE_PATH`: `poster_template.png`
- `REMBG_MODEL`: `u2netp` (lighter model for the free memory limit)

Do not upload `.env` or `.venv` to GitHub. Commit `poster_template.png`.

Render free web services sleep after 15 minutes without inbound traffic. Telegram webhook updates may wake the service, but a cold start can delay processing. The free instance has 512 MB RAM; image segmentation may still exceed that limit.
