import asyncio
import unittest

from evals import InvocationResult, ToolCall, invoke_target


class TargetInvocationTests(unittest.IsolatedAsyncioTestCase):
    async def test_normalizes_plain_sync_return_value(self) -> None:
        def target(case_input):
            return {"answer": case_input["question"]}

        result = await invoke_target(target, {"question": "active"})

        self.assertEqual(result.output, {"answer": "active"})
        self.assertIsNone(result.tool_calls)
        self.assertIsNone(result.error)
        self.assertGreaterEqual(result.duration_ms, 0)

    async def test_awaits_async_target(self) -> None:
        async def target(case_input):
            await asyncio.sleep(0)
            return case_input.upper()

        result = await invoke_target(target, "hello")

        self.assertEqual(result.output, "HELLO")
        self.assertIsNone(result.error)

    async def test_awaits_an_awaitable_returned_by_sync_callable(self) -> None:
        async def produce(value):
            return value * 2

        def target(case_input):
            return produce(case_input)

        result = await invoke_target(target, 3)

        self.assertEqual(result.output, 6)

    async def test_preserves_rich_result_without_mutating_original(self) -> None:
        target_result = InvocationResult(
            output="active",
            tool_calls=[
                ToolCall(
                    name="get_active_insurance",
                    arguments={"customer_id": "123"},
                )
            ],
            duration_ms=999,
            metadata={"provider": "example"},
        )

        result = await invoke_target(lambda _: target_result, "input")

        self.assertIsNot(result, target_result)
        self.assertEqual(result.output, "active")
        self.assertEqual(result.tool_calls, target_result.tool_calls)
        self.assertEqual(result.metadata, {"provider": "example"})
        self.assertNotEqual(result.duration_ms, 999)
        self.assertEqual(target_result.duration_ms, 999)

    async def test_captures_sync_exception(self) -> None:
        def target(_):
            raise ValueError("invalid customer")

        result = await invoke_target(target, "input")

        self.assertIsNone(result.output)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.error.type, "ValueError")
        self.assertEqual(result.error.message, "invalid customer")
        self.assertIn("raise ValueError", result.error.traceback)

    async def test_captures_async_exception(self) -> None:
        async def target(_):
            await asyncio.sleep(0)
            raise RuntimeError("provider unavailable")

        result = await invoke_target(target, "input")

        self.assertIsNotNone(result.error)
        self.assertEqual(result.error.type, "RuntimeError")
        self.assertEqual(result.error.message, "provider unavailable")

    async def test_propagates_cancellation(self) -> None:
        async def target(_):
            raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await invoke_target(target, "input")


if __name__ == "__main__":
    unittest.main()
