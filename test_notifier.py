import tempfile
import unittest
from pathlib import Path

from sentinel.notifier import AlertNotifier, build_alert_payload, format_alert_message, should_dispatch


class NotifierTests(unittest.TestCase):
    def test_safety_event_never_suppressed_by_benign_ai(self):
        self.assertTrue(should_dispatch("POSSIBLE_FALL", "MEDIUM", "not_suspicious", 10.0))
        self.assertTrue(should_dispatch("SAFETY_CONCERN", "HIGH", "not_suspicious", 0.0))
        self.assertTrue(should_dispatch("REPEATED_MOVEMENT", "HIGH", "safety_concern", 100.0))

    def test_benign_ai_suppresses_non_safety_rule_warning(self):
        self.assertFalse(should_dispatch("REPEATED_MOVEMENT", "HIGH", "not_suspicious", 20.0))
        self.assertTrue(should_dispatch("REPEATED_MOVEMENT", "MEDIUM", "suspicious", 80.0))

    def test_unconfigured_notifier_reports_explicit_status(self):
        notifier = AlertNotifier(webhook_url="", telegram_token="", telegram_chat_id="")
        payload = build_alert_payload("POSSIBLE_FALL", 2, "MEDIUM", ai_classification="safety_concern")
        res = notifier.dispatch(payload)
        self.assertEqual(res["status"], "unconfigured")
        self.assertEqual(res["results"], [])

    def test_webhook_dispatch_cooldown_and_retry(self):
        calls = []
        sleeps = []
        now = [100.0]

        def fake_post(url, body, timeout):
            calls.append((url, body))
            if len(calls) == 1:
                raise OSError("temporary network blip")
            return 200, '{"ok": true}'

        notifier = AlertNotifier(
            webhook_url="https://example.com/hook",
            telegram_token="",
            telegram_chat_id="",
            cooldown_seconds=10.0,
            retry_delays=(2.0, 5.0),
            post_json_fn=fake_post,
            sleep_fn=sleeps.append,
            clock_fn=lambda: now[0],
        )
        payload = build_alert_payload(
            "SUSPICIOUS_LOITERING", 1, "HIGH", fused_score=85.0,
            ai_classification="suspicious", ai_summary="Repeated tampering gestures."
        )
        first = notifier.dispatch(payload)
        self.assertEqual(first["status"], "sent")
        self.assertEqual(first["results"][0]["attempts"], 2)
        self.assertEqual(sleeps, [2.0])

        # Within cooldown window -> suppressed as cooldown
        now[0] = 105.0
        second = notifier.dispatch(payload)
        self.assertEqual(second["status"], "cooldown")

        # After cooldown expires -> dispatches again
        now[0] = 112.0
        third = notifier.dispatch(payload)
        self.assertEqual(third["status"], "sent")

    def test_discord_and_telegram_photo_payloads(self):
        json_calls = []
        photo_calls = []

        def fake_json(url, body, timeout):
            json_calls.append((url, body))
            return 204, ""

        def fake_photo(token, chat_id, caption, path, timeout):
            photo_calls.append((token, chat_id, caption, path.name))
            return 200, '{"ok": true}'

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "fall_01.jpg"
            snap.write_bytes(b"\xff\xd8\xff\xd9")
            notifier = AlertNotifier(
                webhook_url="https://discord.com/api/webhooks/123/abc",
                telegram_token="tok",
                telegram_chat_id="999",
                post_json_fn=fake_json,
                post_photo_fn=fake_photo,
                sleep_fn=lambda _: None,
            )
            payload = build_alert_payload(
                "POSSIBLE_FALL", 4, "MEDIUM", ai_classification="not_suspicious",
                ai_summary="Person lying on floor.", snapshot_path=str(snap), video_seconds=12.4
            )
            text = format_alert_message(payload)
            self.assertIn("SAFETY ALERT", text)
            self.assertIn("fall_01.jpg", text)
            res = notifier.dispatch(payload)
            self.assertEqual(res["status"], "sent")
            self.assertIn("content", json_calls[0][1])
            self.assertEqual(photo_calls[0][3], "fall_01.jpg")


if __name__ == "__main__":
    unittest.main()
