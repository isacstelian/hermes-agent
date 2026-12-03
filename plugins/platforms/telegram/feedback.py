"""Magic routine feedback keyboards and authorized callbacks."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

def _build_inline_keyboard(value: Any) -> Any:
    """Build a Telegram keyboard from the plugin-neutral metadata shape."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    if not isinstance(value, list) or not value:
        return None
    rows = []
    for row in value:
        if not isinstance(row, list) or not row:
            return None
        buttons = []
        for button in row:
            if not isinstance(button, dict):
                return None
            label = button.get("text")
            callback_data = button.get("callback_data")
            if label is None or callback_data is None:
                return None
            callback_data = str(callback_data)
            if not callback_data or len(callback_data.encode("utf-8")) > 64:
                return None
            buttons.append(
                InlineKeyboardButton(text=str(label), callback_data=callback_data)
            )
        rows.append(buttons)
    return InlineKeyboardMarkup(rows)


async def _handle_plugin_callback_query(
    self,
    query: Any,
    data: str,
    *,
    chat_id: Any,
    chat_type: Any,
    thread_id: Any,
    user_id: Any,
) -> bool:
    """Dispatch an authorized, otherwise-unmatched callback to plugins."""
    try:
        from hermes_cli.plugins import has_hook, invoke_hook

        if not has_hook("telegram_callback_query"):
            return False
        if not self._is_callback_user_authorized(
            str(user_id or ""),
            chat_id=chat_id,
            chat_type=str(chat_type) if chat_type is not None else None,
            thread_id=thread_id,
            user_name=getattr(query.from_user, "first_name", None),
        ):
            return False
        results = invoke_hook(
            "telegram_callback_query",
            data=data,
            chat_id=str(chat_id) if chat_id is not None else None,
            thread_id=str(thread_id) if thread_id is not None else None,
            message_id=(
                str(getattr(getattr(query, "message", None), "message_id"))
                if getattr(getattr(query, "message", None), "message_id", None)
                is not None
                else None
            ),
            user_id=str(user_id) if user_id is not None else None,
        )
        for result in results:
            if not isinstance(result, dict) or result.get("handled") is not True:
                continue
            answer_text = result.get("answer_text")
            if answer_text:
                await query.answer(text=str(answer_text)[:200])
            else:
                await query.answer()
            if "edit_text" in result:
                await query.edit_message_text(
                    text=str(result["edit_text"]),
                    reply_markup=(
                        _build_inline_keyboard(result["telegram_inline_keyboard"])
                        if result.get("telegram_inline_keyboard") is not None
                        else None
                    ),
                )
            elif result.get("clear_keyboard"):
                await query.edit_message_reply_markup(reply_markup=None)
            elif result.get("telegram_inline_keyboard") is not None:
                markup = _build_inline_keyboard(result["telegram_inline_keyboard"])
                if markup is not None:
                    await query.edit_message_reply_markup(reply_markup=markup)
            return True
    except Exception:
        logger.debug("telegram_callback_query hook failed", exc_info=True)
    return False


