
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from telegram import Update
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

BOT_TOKEN = (os.getenv("BOT_TOKEN") or "").strip()
GROUP_ID_TEXT = (os.getenv("PRIVATE_GROUP_ID") or "").strip()

TEMPLATE_PATH = Path(
    os.getenv("TEMPLATE_PATH", "poster_template.png").strip()
)

if not TEMPLATE_PATH.is_absolute():
    TEMPLATE_PATH = BASE_DIR / TEMPLATE_PATH

WEBHOOK_SECRET = (
    os.getenv("WEBHOOK_SECRET") or ""
).strip()

WEBHOOK_URL = (
    os.getenv("WEBHOOK_URL")
    or os.getenv("RENDER_EXTERNAL_URL")
    or ""
).strip().rstrip("/")

PORT = int(os.getenv("PORT", "10000"))

# Keep image memory usage manageable.
MAX_IMAGE_SIDE = 1600
DETECTION_MAX_SIDE = 640

# Only one expensive poster operation at a time.
poster_lock = asyncio.Lock()

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is missing.")

if not GROUP_ID_TEXT:
    raise RuntimeError("PRIVATE_GROUP_ID is missing.")

try:
    PRIVATE_GROUP_ID = int(GROUP_ID_TEXT)
except ValueError as exc:
    raise RuntimeError(
        "PRIVATE_GROUP_ID must be a numeric Telegram chat ID."
    ) from exc

if not TEMPLATE_PATH.exists():
    raise FileNotFoundError(
        f"Poster template not found: {TEMPLATE_PATH}"
    )

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger("poster-bot")


# ==================================================
# IMAGE LOADING AND RESIZING
# ==================================================

def load_photo(photo_bytes: bytes) -> Image.Image:
    """
    Open an image, correct its orientation and reduce its dimensions.
    This helps prevent large source photos from consuming excessive RAM.
    """

    if not photo_bytes:
        raise ValueError("The received image is empty.")

    with Image.open(BytesIO(photo_bytes)) as source:
        source = ImageOps.exif_transpose(source)
        source.thumbnail(
            (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
            Image.Resampling.LANCZOS,
        )
        photo = source.convert("RGB")

    if photo.width < 2 or photo.height < 2:
        raise ValueError("The received image has invalid dimensions.")

    return photo


# ==================================================
# LIGHTWEIGHT FOREGROUND DETECTION
# ==================================================

def detect_subject_bbox(
    photo: Image.Image,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Estimate the foreground subject with OpenCV GrabCut.

    This is a lightweight heuristic, not an AI object detector.
    It works best when the main subject is reasonably separated
    from the background.
    """

    try:
        original_width, original_height = photo.size

        detection = photo.copy()
        detection.thumbnail(
            (DETECTION_MAX_SIDE, DETECTION_MAX_SIDE),
            Image.Resampling.LANCZOS,
        )

        image = cv2.cvtColor(
            np.asarray(detection),
            cv2.COLOR_RGB2BGR,
        )

        height, width = image.shape[:2]

        if width < 40 or height < 40:
            return None

        mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        # A small outer border is considered background.
        border_x = max(2, int(width * 0.035))
        border_y = max(2, int(height * 0.035))

        mask[:, :] = cv2.GC_PR_BGD

        mask[:border_y, :] = cv2.GC_BGD
        mask[-border_y:, :] = cv2.GC_BGD
        mask[:, :border_x] = cv2.GC_BGD
        mask[:, -border_x:] = cv2.GC_BGD

        # Most of the interior is treated as probable foreground.
        inner_left = border_x
        inner_top = border_y
        inner_width = width - 2 * border_x
        inner_height = height - 2 * border_y

        rect = (
            inner_left,
            inner_top,
            inner_width,
            inner_height,
        )

        background_model = np.zeros(
            (1, 65),
            dtype=np.float64,
        )

        foreground_model = np.zeros(
            (1, 65),
            dtype=np.float64,
        )

        cv2.grabCut(
            image,
            mask,
            rect,
            background_model,
            foreground_model,
            3,
            cv2.GC_INIT_WITH_RECT,
        )

        foreground = np.where(
            (mask == cv2.GC_FGD)
            | (mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)

        # Remove tiny isolated regions.
        kernel = np.ones(
            (3, 3),
            dtype=np.uint8,
        )

        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_OPEN,
            kernel,
            iterations=1,
        )

        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                foreground,
                connectivity=8,
            )
        )

        if count <= 1:
            return None

        minimum_area = max(
            30,
            int(width * height * 0.015),
        )

        candidates = []

        for index in range(1, count):
            x, y, w, h, area = stats[index]

            if area >= minimum_area:
                candidates.append(
                    (
                        int(x),
                        int(y),
                        int(x + w),
                        int(y + h),
                        int(area),
                    )
                )

        if not candidates:
            return None

        # Select the largest foreground region.
        x1, y1, x2, y2, area = max(
            candidates,
            key=lambda item: item[4],
        )

        # Reject a detection that covers almost the whole image.
        if area > width * height * 0.96:
            logger.info(
                "Foreground detection covered nearly the entire image."
            )
            return None

        scale_x = original_width / width
        scale_y = original_height / height

        bbox = (
            max(0, int(x1 * scale_x)),
            max(0, int(y1 * scale_y)),
            min(original_width, int(x2 * scale_x)),
            min(original_height, int(y2 * scale_y)),
        )

        logger.info("OpenCV foreground estimate: %s", bbox)

        return bbox

    except Exception:
        logger.exception(
            "OpenCV foreground detection failed; using centered crop."
        )
        return None


# ==================================================
# TEMPLATE OPENING
# ==================================================

def get_portrait_window(template: Image.Image):

    alpha = np.asarray(
        template.getchannel("A")
    )

    transparent = (
        alpha < 16
    ).astype(np.uint8)

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            transparent,
            connectivity=8,
        )
    )

    if count <= 1:
        raise RuntimeError(
            "No transparent portrait opening found in the template."
        )

    largest_label = 1 + int(
        np.argmax(stats[1:, cv2.CC_STAT_AREA])
    )

    opening_mask = (
        labels == largest_label
    ).astype(np.uint8) * 255

    ys, xs = np.where(opening_mask > 0)

    if len(xs) == 0:
        raise RuntimeError(
            "The portrait opening is empty."
        )

    bounds = (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    )

    return bounds, Image.fromarray(opening_mask, mode="L")


# ==================================================
# SUBJECT-AWARE CROPPING
# ==================================================

def crop_around_subject(
    photo: Image.Image,
    target_size,
    subject_bbox=None,
    margin: float = 0.18,
) -> Image.Image:

    target_width, target_height = target_size

    image_width, image_height = photo.size

    target_ratio = (
        target_width / target_height
    )

    if subject_bbox:

        x1, y1, x2, y2 = subject_bbox

        subject_width = max(1, x2 - x1)
        subject_height = max(1, y2 - y1)

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        needed_width = (
            subject_width * (1 + 2 * margin)
        )

        needed_height = (
            subject_height * (1 + 2 * margin)
        )

        crop_width = max(
            needed_width,
            needed_height * target_ratio,
        )

        crop_height = (
            crop_width / target_ratio
        )

    else:

        center_x = image_width / 2
        center_y = image_height / 2

        crop_width = image_width
        crop_height = (
            crop_width / target_ratio
        )

        if crop_height > image_height:
            crop_height = image_height
            crop_width = (
                crop_height * target_ratio
            )

    max_crop_width = min(
        image_width,
        image_height * target_ratio,
    )

    max_crop_height = (
        max_crop_width / target_ratio
    )

    if crop_width > max_crop_width:
        crop_width = max_crop_width
        crop_height = max_crop_height

    left = center_x - crop_width / 2
    top = center_y - crop_height / 2

    left = max(
        0,
        min(left, image_width - crop_width),
    )

    top = max(
        0,
        min(top, image_height - crop_height),
    )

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


# ==================================================
# CREATE POSTER
# ==================================================

def create_poster(photo_bytes: bytes) -> BytesIO:

    logger.info("Starting lightweight poster generation.")

    photo = load_photo(photo_bytes)

    logger.info(
        "Source image prepared: %s x %s",
        photo.width,
        photo.height,
    )

    template = Image.open(
        TEMPLATE_PATH
    ).convert("RGBA")

    (x1, y1, x2, y2), opening_mask = (
        get_portrait_window(template)
    )

    target_size = (
        x2 - x1,
        y2 - y1,
    )

    logger.info(
        "Portrait opening: %s x %s",
        target_size[0],
        target_size[1],
    )

    subject_bbox = detect_subject_bbox(photo)

    if subject_bbox:
        logger.info("Using detected subject for cropping.")
    else:
        logger.info(
            "No reliable subject detected; using centered crop."
        )

    fitted_photo = crop_around_subject(
        photo,
        target_size,
        subject_bbox=subject_bbox,
    )

    # Place the photo at the exact template coordinates.
    photo_layer = Image.new(
        "RGBA",
        template.size,
        (0, 0, 0, 0),
    )

    photo_layer.paste(
        fitted_photo.convert("RGBA"),
        (x1, y1),
    )

    # Preserve the original lower-edge cyan fade.
    opening_array = np.asarray(
        opening_mask,
        dtype=np.float32,
    )

    fade_start = 0.68
    fade_end = 0.98

    yy = np.arange(
        template.height,
        dtype=np.float32,
    )[:, None]

    relative_y = (
        (yy - y1) / max(1, y2 - y1)
    )

    fade = np.clip(
        (fade_end - relative_y)
        / (fade_end - fade_start),
        0.0,
        1.0,
    )

    fade = np.where(
        relative_y <= fade_start,
        1.0,
        fade,
    )

    fade = np.where(
        relative_y >= fade_end,
        0.0,
        fade,
    )

    combined_alpha = np.clip(
        opening_array * fade,
        0,
        255,
    ).astype(np.uint8)

    photo_layer.putalpha(
        Image.fromarray(
            combined_alpha,
            mode="L",
        )
    )

    logger.info("Compositing poster layers.")

    result = Image.alpha_composite(
        photo_layer,
        template,
    )

    background = Image.new(
        "RGBA",
        result.size,
        (255, 255, 255, 255),
    )

    final_image = Image.alpha_composite(
        background,
        result,
    ).convert("RGB")

    output = BytesIO()

    final_image.save(
        output,
        format="JPEG",
        quality=90,
        optimize=True,
    )

    output.seek(0)
    output.name = "poster.jpg"

    logger.info("Poster generation completed.")

    return output


# ==================================================
# TELEGRAM COMMANDS
# ==================================================

async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    message = update.effective_message

    if message:
        await message.reply_text(
            "Welcome! Send me a photo and I'll place its "
            "main subject inside the left frame of the poster."
        )


async def show_chat_id(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    message = update.effective_message

    if message:
        await message.reply_text(
            f"This chat's ID is: {message.chat_id}"
        )


async def test_group(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    message = update.effective_message

    if not message:
        return

    try:

        sent = await context.bot.send_message(
            chat_id=PRIVATE_GROUP_ID,
            text=(
                "Poster bot connection test: "
                "the bot can send messages here."
            ),
        )

        await message.reply_text(
            "Group test succeeded. Telegram accepted "
            f"the message for chat ID {sent.chat_id}."
        )

    except TelegramError as exc:

        logger.exception("Group test failed.")

        await message.reply_text(
            "Group test failed.\n"
            f"{type(exc).__name__}: {exc}"
        )


# ==================================================
# FORWARD ORIGINAL IMAGE TO PRIVATE GROUP
# ==================================================

async def send_original_to_group(
    message,
    context,
    photo_bytes: bytes,
):

    try:

        await context.bot.forward_message(
            chat_id=PRIVATE_GROUP_ID,
            from_chat_id=message.chat_id,
            message_id=message.message_id,
        )

        logger.info("Original image forwarded to group.")

        return True, "forwarded"

    except TelegramError as forward_error:

        logger.warning(
            "Forward failed: %s",
            forward_error,
        )

    try:

        await context.bot.copy_message(
            chat_id=PRIVATE_GROUP_ID,
            from_chat_id=message.chat_id,
            message_id=message.message_id,
        )

        logger.info("Original image copied to group.")

        return True, "copied"

    except TelegramError as copy_error:

        logger.warning(
            "Copy failed: %s",
            copy_error,
        )

    try:

        raw_file = BytesIO(photo_bytes)
        raw_file.name = "original_image.jpg"

        if message.document and message.document.file_name:
            raw_file.name = message.document.file_name

        await context.bot.send_document(
            chat_id=PRIVATE_GROUP_ID,
            document=raw_file,
            caption="Original image received by the poster bot.",
        )

        logger.info("Original image uploaded to group.")

        return True, "uploaded as file"

    except TelegramError as upload_error:

        logger.exception("All original delivery methods failed.")

        return False, (
            f"Forward: {forward_error}\n"
            f"Copy: {copy_error}\n"
            f"Upload: {upload_error}"
        )


# ==================================================
# HANDLE IMAGE
# ==================================================

async def handle_image(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    message = update.effective_message

    if not message:
        return

    try:

        logger.info(
            "Image received from chat %s.",
            message.chat_id,
        )

        if message.photo:

            telegram_file = await message.photo[-1].get_file()

        elif message.document:

            mime_type = (
                message.document.mime_type or ""
            ).lower()

            if not mime_type.startswith("image/"):
                await message.reply_text(
                    "Please send an image file or photo."
                )
                return

            telegram_file = await message.document.get_file()

        else:

            await message.reply_text(
                "Please send a photo."
            )
            return

        logger.info("Downloading source image.")

        photo_bytes = bytes(
            await telegram_file.download_as_bytearray()
        )

        logger.info(
            "Image downloaded: %s bytes.",
            len(photo_bytes),
        )

        # Preserve the original image in the private group.
        sent_to_group, group_method = (
            await send_original_to_group(
                message,
                context,
                photo_bytes,
            )
        )

        # Serialize poster processing to limit peak memory usage.
        logger.info("Waiting for poster processing slot.")

        async with poster_lock:

            logger.info("Poster processing slot acquired.")

            poster = await asyncio.to_thread(
                create_poster,
                photo_bytes,
            )

        logger.info("Sending finished poster to user.")

        await message.reply_photo(
            photo=poster,
            caption="Your poster is ready!",
            connect_timeout=30,
            read_timeout=60,
            write_timeout=60,
            pool_timeout=30,
        )

        logger.info("Poster delivered successfully.")

        if not sent_to_group:

            await message.reply_text(
                "Your poster was created, but the original "
                "image could not be sent to the private group.\n"
                f"Details: {group_method}"
            )

    except (UnidentifiedImageError, OSError, ValueError) as exc:

        logger.exception("Invalid or unreadable image.")

        await message.reply_text(
            "I couldn't read that image. Please try another image."
        )

    except Exception:

        logger.exception("Image processing failed.")

        try:
            await message.reply_text(
                "Sorry, I couldn't create your poster. "
                "Please try again later."
            )
        except TelegramError:
            logger.exception("Could not send failure message.")


# ==================================================
# TELEGRAM APPLICATION
# ==================================================

telegram_app = (
    Application.builder()
    .token(BOT_TOKEN)
    .build()
)

telegram_app.add_handler(
    CommandHandler("start", start)
)

telegram_app.add_handler(
    CommandHandler("id", show_chat_id)
)

telegram_app.add_handler(
    CommandHandler("testgroup", test_group)
)

telegram_app.add_handler(
    MessageHandler(
        filters.PHOTO | filters.Document.IMAGE,
        handle_image,
    )
)


# ==================================================
# FASTAPI WEBHOOK SERVER
# ==================================================

@asynccontextmanager
async def lifespan(_: FastAPI):

    if not WEBHOOK_URL:
        raise RuntimeError(
            "WEBHOOK_URL or RENDER_EXTERNAL_URL is missing."
        )

    if not WEBHOOK_SECRET:
        raise RuntimeError(
            "WEBHOOK_SECRET is missing."
        )

    logger.info("Starting Telegram application.")

    await telegram_app.initialize()
    await telegram_app.start()

    webhook_address = f"{WEBHOOK_URL}/telegram"

    await telegram_app.bot.set_webhook(
        url=webhook_address,
        secret_token=WEBHOOK_SECRET,
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )

    logger.info(
        "Webhook registered: %s",
        webhook_address,
    )

    logger.info(
        "Poster bot is running. Destination group: %s",
        PRIVATE_GROUP_ID,
    )

    try:
        yield

    finally:

        logger.info("Stopping Telegram application.")

        await telegram_app.stop()
        await telegram_app.shutdown()


app = FastAPI(
    title="Lightweight Telegram Poster Bot",
    lifespan=lifespan,
)


@app.get("/")
async def health_check():

    return {
        "status": "ok",
        "service": "telegram-poster-bot",
    }


@app.get("/health")
async def health():

    return {
        "status": "healthy",
    }


@app.post("/telegram")
async def telegram_webhook(request: Request):

    supplied_secret = request.headers.get(
        "X-Telegram-Bot-Api-Secret-Token",
        "",
    )

    if supplied_secret != WEBHOOK_SECRET:
        raise HTTPException(
            status_code=403,
            detail="Invalid webhook secret",
        )

    try:

        payload = await request.json()

        update = Update.de_json(
            payload,
            telegram_app.bot,
        )

        await telegram_app.process_update(update)

    except Exception:

        logger.exception("Webhook update processing failed.")

        return JSONResponse(
            {"ok": False},
            status_code=200,
        )

    return {"ok": True}


# ==================================================
# START SERVER
# ==================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        workers=1,
    )
