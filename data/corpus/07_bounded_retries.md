# Bounded Retries and Graceful Failure

External LLM and retrieval calls fail transiently due to timeouts, rate limits, or
temporary local server restarts.

Production agent graphs wrap external calls in a bounded retry policy (such as
maximum 2 retries) and route persistent failures to a graceful failure node.

The failure node records the error in the execution trace and returns a clear
diagnostic message rather than crashing the entire process with an unhandled trace.
