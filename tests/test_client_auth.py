import unittest
from unittest.mock import patch

import requests


class ClientAuthTest(unittest.TestCase):
    def test_history_requests_use_chat_credentials(self):
        with patch.dict("os.environ", {
            "API_BASE_URL": "http://admin",
            "CLIENT_BASE_URL": "http://chat",
            "API_TOKEN": "admin-test-token",
            "RAG_INBOUND_TOKEN": "chat-test-token",
            "LLM_PROVIDER": "groq",
            "GROQ_API_KEY": "test-key",
        }):
            import client
            from security import current_user_id

        response = requests.Response()
        response.status_code = 200
        response._content = b'{"law_text":"statute","chats":[]}'

        user_context = current_user_id.set("42")
        try:
            with patch.object(requests.Session, "send", return_value=response) as send:
                client.store_chat("session", "demo question", "demo answer")
                client.get_chats("session")
                client.fetch_full_law("1")
        finally:
            current_user_id.reset(user_context)

        write, read, admin = [call.args[0] for call in send.call_args_list]
        for request, method in ((write, "POST"), (read, "GET")):
            self.assertEqual(request.method, method)
            self.assertEqual(request.url, "http://chat/api/chat/sessions/session/chats")
            self.assertEqual(request.headers["Authorization"], "Bearer chat-test-token")
            self.assertEqual(request.headers["X-User-Id"], "42")
        self.assertEqual(admin.url, "http://admin/api/v1/nodes/1/law-path")
        self.assertEqual(admin.headers["Authorization"], "Bearer admin-test-token")
        self.assertNotIn("X-User-Id", admin.headers)
