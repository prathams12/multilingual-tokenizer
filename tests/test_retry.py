
import unittest
from unittest.mock import Mock, patch

from retry import retry_operation


class TestRetry(unittest.TestCase):

    def test_success_without_retry(self):

        operation = Mock(return_value="success")

        result = retry_operation(operation)

        self.assertEqual(result, "success")
        self.assertEqual(operation.call_count, 1)

    @patch("retry.time.sleep")
    def test_success_after_failure(self, mock_sleep):

        operation = Mock(
            side_effect=[
                ConnectionError("Network failure"),
                "success",
            ]
        )

        result = retry_operation(operation)

        self.assertEqual(result, "success")
        self.assertEqual(operation.call_count, 2)

        mock_sleep.assert_called_once_with(2)

    @patch("retry.time.sleep")
    def test_exponential_backoff(self, mock_sleep):

        operation = Mock(
            side_effect=[
                ConnectionError(),
                ConnectionError(),
                ConnectionError(),
                "success",
            ]
        )

        result = retry_operation(operation)

        delays = [
            call.args[0]
            for call in mock_sleep.call_args_list
        ]

        self.assertEqual(result, "success")
        self.assertEqual(delays, [2, 4, 8])

    @patch("retry.time.sleep")
    def test_maximum_retries(self, mock_sleep):

        operation = Mock(
            side_effect=ConnectionError(
                "Persistent failure"
            )
        )

        with self.assertRaises(ConnectionError):

            retry_operation(
                operation,
                max_retries=3,
            )

        self.assertEqual(operation.call_count, 4)
        self.assertEqual(mock_sleep.call_count, 3)

    @patch("retry.time.sleep")
    def test_non_retryable_error(self, mock_sleep):

        operation = Mock(
            side_effect=ValueError(
                "Invalid configuration"
            )
        )

        with self.assertRaises(ValueError):

            retry_operation(operation)

        self.assertEqual(operation.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("retry.time.sleep")
    def test_maximum_delay(self, mock_sleep):

        operation = Mock(
            side_effect=[
                ConnectionError(),
                ConnectionError(),
                ConnectionError(),
                "success",
            ]
        )

        retry_operation(
            operation,
            initial_delay=2,
            max_delay=3,
        )

        delays = [
            call.args[0]
            for call in mock_sleep.call_args_list
        ]

        self.assertEqual(delays, [2, 3, 3])


if __name__ == "__main__":
    unittest.main()
