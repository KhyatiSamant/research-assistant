# Tool Use Safety and Input Validation

Every tool exposed to an agent should validate arguments before execution using
strict schemas, bounds checks, and allowlists.

For SQL-backed stores, always use parameterized queries rather than string
interpolation so user questions or LLM outputs cannot alter SQL structure.

Keep secrets such as API keys in environment variables outside source control.
