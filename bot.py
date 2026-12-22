import logging
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageOps
from telegram import Update
from telegram.error import TelegramError
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

BOT_TOKEN = (os.getenv("BOT_TOKEN") or "").strip()
_group_id = (os.getenv("PRIVATE_GROUP_ID") or "").strip()
TEMPLATE_PATH = Path(
    os.getenv("TEMPLATE_PATH", "poster_template.png").strip()
)

if not TEMPLATE_PATH.is_absolute():
    TEMPLATE_PATH = BASE_DIR / TEMPLATE_PATH

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is missing from .env")

if not _group_id:
    raise RuntimeError(
        "PRIVATE_GROUP_ID is missing from .env. "
        "Add the group ID, or use /id in the destination group."
    )

try:
    PRIVATE_GROUP_ID = int(_group_id)
except ValueError as exc:
    raise RuntimeError(
        "PRIVATE_GROUP_ID must be a numeric Telegram chat ID, "
        "for example -1001234567890."
    ) from exc

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# --------------------------------------------------
# GENERAL SUBJECT DETECTION
# --------------------------------------------------
# rembg/U2-Net can segment people, animals, products and many other
# foreground subjects. If it is not installed or its model cannot load,
# the bot safely falls back to a centered crop.

_REMBG_SESSION = None
_REMBG_AVAILABLE = False

try:
    from rembg import new_session, remove

    REMBG_MODEL = (os.getenv("REMBG_MODEL") or "u2netp").strip()
    _REMBG_SESSION = new_session(REMBG_MODEL)
    _REMBG_AVAILABLE = True
    logger.info("General subject detection enabled (rembg/%s).", REMBG_MODEL)
except Exception:
    logger.exception(
        "Could not initialize rembg. The bot will use centered cropping."
    )


def get_subject_bbox(photo: Image.Image) -> Optional[Tuple[int, int, int, int]]:
    """Detect the main foreground subject and return its bounding box."""
    if not _REMBG_AVAILABLE:
        return None

    try:
        source = BytesIO()
        photo.convert("RGB").save(source, format="PNG")

        mask_bytes = remove(
            source.getvalue(),
            session=_REMBG_SESSION,
            only_mask=True,
        )

        mask = Image.open(BytesIO(mask_bytes)).convert("L")
        mask_array = np.asarray(mask)

        # Remove weak segmentation noise.
        foreground = (mask_array > 48).astype(np.uint8)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            foreground,
            connectivity=8,
        )

        if count <= 1:
            return None

        image_area = photo.width * photo.height
        min_area = max(100, int(image_area * 0.001))
        candidates = []

        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if area >= min_area:
                candidates.append(
                    (
                        int(x),
                        int(y),
                        int(x + width),
                        int(y + height),
                        int(area),
                    )
                )

        if not candidates:
            return None

        # The largest connected foreground region is treated as the main
        # subject. This works for common single-person/product/animal photos.
        x1, y1, x2, y2, _ = max(candidates, key=lambda item: item[4])
        return x1, y1, x2, y2

    except Exception:
        logger.exception("Subject segmentation failed; using centered crop.")
        return None


# --------------------------------------------------
# TEMPLATE OPENING
# --------------------------------------------------

def get_portrait_window(template: Image.Image):
    """
    Find the largest transparent connected component in the template.
    The supplied template's left portrait opening is this component.
    """
    alpha = np.asarray(template.getchannel("A"))
    transparent = (alpha < 16).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        transparent,
        connectivity=8,
    )

    if count <= 1:
        raise RuntimeError(
            "No transparent portrait opening found in poster_template.png. "
            "The template must be a PNG with a transparent photo opening."
        )

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    opening_mask = (labels == largest_label).astype(np.uint8) * 255

    ys, xs = np.where(opening_mask > 0)
    if len(xs) == 0:
        raise RuntimeError("The transparent portrait opening is empty.")

    bounds = (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    )
    return bounds, Image.fromarray(opening_mask, mode="L")


# --------------------------------------------------
# SUBJECT-AWARE CROP
# --------------------------------------------------

def crop_around_subject(
    photo: Image.Image,
    target_size,
    subject_bbox=None,
    margin: float = 0.18,
) -> Image.Image:
    """
    Crop to the opening's aspect ratio while keeping the detected subject
    near the center. The image is never stretched.
    """
    target_width, target_height = target_size
    image_width, image_height = photo.size
    target_ratio = target_width / target_height

    if subject_bbox:
        x1, y1, x2, y2 = subject_bbox
        subject_width = max(1, x2 - x1)
        subject_height = max(1, y2 - y1)
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # Expand the subject box to leave breathing room around it.
        needed_width = subject_width * (1 + 2 * margin)
        needed_height = subject_height * (1 + 2 * margin)

        crop_width = max(needed_width, needed_height * target_ratio)
        crop_height = crop_width / target_ratio
    else:
        center_x = image_width / 2
        center_y = image_height / 2
        crop_width = image_width
        crop_height = crop_width / target_ratio

        if crop_height > image_height:
            crop_height = image_height
            crop_width = crop_height * target_ratio

    # A crop must fit inside the source image. Keep the required aspect ratio.
    max_crop_width = min(image_width, image_height * target_ratio)
    max_crop_height = max_crop_width / target_ratio

    if crop_width > max_crop_width:
        crop_width = max_crop_width
        crop_height = max_crop_height

    left = center_x - crop_width / 2
    top = center_y - crop_height / 2

    # Shift the crop inside the image boundaries without changing its size.
    left = max(0, min(left, image_width - crop_width))
    top = max(0, min(top, image_height - crop_height))

    right = left + crop_width
    bottom = top + crop_height

    cropped = photo.crop(
        (
            int(round(left)),
            int(round(top)),
            int(round(right)),
            int(round(bottom)),
        )
    )

    return cropped.resize(
        target_size,
        Image.Resampling.LANCZOS,
    )


# --------------------------------------------------
# CREATE POSTER
# --------------------------------------------------

def create_poster(photo_bytes: bytes) -> BytesIO:
    template = Image.open(TEMPLATE_PATH).convert("RGBA")

    photo = Image.open(BytesIO(photo_bytes))
    photo = ImageOps.exif_transpose(photo).convert("RGB")

    (x1, y1, x2, y2), opening_mask = get_portrait_window(template)
    target_size = (x2 - x1, y2 - y1)

    subject_bbox = get_subject_bbox(photo)
    if subject_bbox:
        logger.info("Main foreground subject detected: %s", subject_bbox)
    else:
        logger.info("No subject mask available; using centered crop.")

    fitted_photo = crop_around_subject(
        photo,
        target_size,
        subject_bbox=subject_bbox,
    )

    # Place the fitted image in template coordinates. opening_mask is
    # already full-template-sized, so apply it directly without offsetting it.
    photo_layer = Image.new("RGBA", template.size, (0, 0, 0, 0))
    photo_layer.paste(fitted_photo.convert("RGBA"), (x1, y1))

    # Feather the lower portrait edge into the template's cyan gradient panel.
    # This creates a smooth Photoshop-like fade instead of a hard/torn edge.
    opening_array = np.asarray(opening_mask, dtype=np.float32)
    fade_start = 0.68  # start blending at 68% of the portrait opening height
    fade_end = 0.98    # fully reveal the template near the bottom
    yy = np.arange(template.height, dtype=np.float32)[:, None]
    relative_y = (yy - y1) / max(1, (y2 - y1))
    fade = np.clip((fade_end - relative_y) / (fade_end - fade_start), 0.0, 1.0)
    fade = np.where(relative_y <= fade_start, 1.0, fade)
    fade = np.where(relative_y >= fade_end, 0.0, fade)
    combined_alpha = np.clip(opening_array * fade, 0, 255).astype(np.uint8)
    photo_layer.putalpha(Image.fromarray(combined_alpha, mode="L"))

    # The template remains on top, preserving its typography and decoration.
    result = Image.alpha_composite(photo_layer, template)

    # Flatten to RGB for reliable Telegram photo delivery.
    background = Image.new("RGBA", result.size, (255, 255, 255, 255))
    final_image = Image.alpha_composite(background, result).convert("RGB")

    output = BytesIO()
    final_image.save(
        output,
        format="JPEG",
        quality=95,
        optimize=True,
    )
    output.seek(0)
    output.name = "poster.jpg"
    return output


# --------------------------------------------------
# COMMANDS
# --------------------------------------------------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_message:
        await update.effective_message.reply_text(
            "Welcome! Send me a photo and I'll place its main subject "
            "inside the left frame of the poster."
        )


async def show_chat_id(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Run /id in the destination group to display its numeric chat ID."""
    message = update.effective_message
    if message:
        await message.reply_text(
            f"This chat's ID is: {message.chat_id}"
        )


async def test_group(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Test whether the bot can send messages to the configured group."""
    message = update.effective_message
    if not message:
        return

    try:
        sent = await context.bot.send_message(
            chat_id=PRIVATE_GROUP_ID,
            text="Poster bot connection test: the bot can send messages here.",
        )
        await message.reply_text(
            f"Group test succeeded. Telegram accepted the message "
            f"for chat ID {sent.chat_id}."
        )
    except TelegramError as exc:
        logger.exception("Configured group test failed")
        await message.reply_text(
            "Group test failed.\n\n"
            f"Telegram error: {type(exc).__name__}: {exc}\n\n"
            "Make sure the bot is a member of the destination group, "
            "the ID is correct, and the bot is allowed to send messages."
        )


# --------------------------------------------------
# SEND ORIGINAL IMAGE TO PRIVATE GROUP
# --------------------------------------------------

async def send_original_to_group(message, context, photo_bytes: bytes):
    """
    Try Telegram forwarding first, then copying. If both fail, upload the
    downloaded original file as a document. Sending as a document avoids
    Telegram photo recompression on this final fallback.
    """
    try:
        await context.bot.forward_message(
            chat_id=PRIVATE_GROUP_ID,
            from_chat_id=message.chat_id,
            message_id=message.message_id,
        )
        logger.info("Original message forwarded to group %s", PRIVATE_GROUP_ID)
        return True, "forwarded"

    except TelegramError as forward_error:
        logger.warning("forward_message failed: %s", forward_error)

    try:
        await context.bot.copy_message(
            chat_id=PRIVATE_GROUP_ID,
            from_chat_id=message.chat_id,
            message_id=message.message_id,
        )
        logger.info("Original message copied to group %s", PRIVATE_GROUP_ID)
        return True, "copied"

    except TelegramError as copy_error:
        logger.warning("copy_message failed: %s", copy_error)

    try:
        # Upload the downloaded source bytes as a file. This is useful when
        # forwarding/copying is blocked by Telegram or the source chat.
        raw_file = BytesIO(photo_bytes)
        raw_file.name = "original_image"

        if message.document and message.document.file_name:
            raw_file.name = message.document.file_name
        elif message.photo:
            raw_file.name = "original_photo.jpg"

        await context.bot.send_document(
            chat_id=PRIVATE_GROUP_ID,
            document=raw_file,
            caption=(
                "Original image received by the poster bot.\n"
                f"Sender ID: {message.from_user.id if message.from_user else 'unknown'}"
            ),
        )
        logger.info("Original image uploaded to group %s", PRIVATE_GROUP_ID)
        return True, "uploaded as file"

    except TelegramError as upload_error:
        logger.exception(
            "All methods failed sending original image to group %s",
            PRIVATE_GROUP_ID,
        )
        return False, (
            f"forward_message: {type(forward_error).__name__}: {forward_error}\n"
            f"copy_message: {type(copy_error).__name__}: {copy_error}\n"
            f"send_document: {type(upload_error).__name__}: {upload_error}"
        )


# --------------------------------------------------
# HANDLE USER IMAGE
# --------------------------------------------------

async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    if not message:
        return

    try:
        if message.photo:
            telegram_file = await message.photo[-1].get_file()
        elif message.document:
            mime_type = (message.document.mime_type or "").lower()
            if not mime_type.startswith("image/"):
                await message.reply_text("Please send an image file or photo.")
                return
            telegram_file = await message.document.get_file()
        else:
            await message.reply_text("Please send a photo.")
            return

        photo_bytes = bytes(await telegram_file.download_as_bytearray())

        # Try to preserve/send the original before generating the poster.
        sent_to_group, group_method = await send_original_to_group(
            message,
            context,
            photo_bytes,
        )

        poster = create_poster(photo_bytes)
        await message.reply_photo(
            photo=poster,
            caption="Your poster is ready!",
        )

        if sent_to_group:
            logger.info("Original image delivered to group using %s", group_method)
        else:
            await message.reply_text(
                "Your poster was created, but I couldn't send the original "
                "image to the private group.\n\n"
                f"Telegram details:\n{group_method}\n\n"
                "Run /testgroup to check the bot's group access. Also run "
                "/id inside the destination group and put that exact number "
                "in PRIVATE_GROUP_ID in your .env file."
            )

    except Exception:
        logger.exception("Image processing failed")
        await message.reply_text(
            "Sorry, something went wrong while creating your poster. "
            "Check the bot terminal for the full error."
        )


# --------------------------------------------------
# WEBHOOK SERVER (Render Web Service)
# --------------------------------------------------

WEBHOOK_SECRET = (os.getenv("WEBHOOK_SECRET") or "").strip()
WEBHOOK_URL = (os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
PORT = int(os.getenv("PORT", "10000"))

if not TEMPLATE_PATH.exists():
    raise FileNotFoundError(f"Template not found: {TEMPLATE_PATH}")

telegram_app = Application.builder().token(BOT_TOKEN).build()
telegram_app.add_handler(CommandHandler("start", start))
telegram_app.add_handler(CommandHandler("id", show_chat_id))
telegram_app.add_handler(CommandHandler("testgroup", test_group))
telegram_app.add_handler(
    MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image)
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not WEBHOOK_URL:
        raise RuntimeError(
            "WEBHOOK_URL is missing. Set it to your Render service URL, "
            "for example https://your-service.onrender.com."
        )
    if not WEBHOOK_SECRET:
        raise RuntimeError(
            "WEBHOOK_SECRET is missing. Set a random secret in Render Environment."
        )

    await telegram_app.initialize()
    await telegram_app.start()
    webhook_address = f"{WEBHOOK_URL}/telegram"
    await telegram_app.bot.set_webhook(
        url=webhook_address,
        secret_token=WEBHOOK_SECRET,
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )
    logger.info("Telegram webhook registered: %s", webhook_address)
    logger.info("Poster bot started. Destination group: %s", PRIVATE_GROUP_ID)

    try:
        yield
    finally:
        await telegram_app.stop()
        await telegram_app.shutdown()


app = FastAPI(title="Telegram Poster Bot", lifespan=lifespan)


@app.get("/")
async def health_check():
    return {"status": "ok", "service": "telegram-poster-bot"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/telegram")
async def telegram_webhook(request: Request):
    supplied_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if supplied_secret != WEBHOOK_SECRET:
        raise HTTPException(status_code=403, detail="Invalid webhook secret")

    try:
        payload = await request.json()
        update = Update.de_json(payload, telegram_app.bot)
        await telegram_app.process_update(update)
    except Exception:
        logger.exception("Failed to process Telegram webhook update")
        # Return 200 to avoid repeatedly retrying a malformed update.
        return JSONResponse({"ok": False}, status_code=200)

    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("bot:app", host="0.0.0.0", port=PORT)
