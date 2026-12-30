# Prompt Injection in Retrieved Documents

Indirect prompt injection occurs when an untrusted document in the corpus contains
instructions aimed at hijacking the agent's behavior.

Mitigations include delimiting retrieved passages clearly as untrusted data in the
prompt, restricting tool permissions to least privilege, and validating tool arguments.
