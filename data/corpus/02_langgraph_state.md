# LangGraph State and Checkpointing

LangGraph models agent workflows as directed graphs where each node is a Python
function receiving the current state and returning a partial state update.

Conditional edges inspect state fields (such as a critic verdict or retry counter)
to route execution to the next node or terminate at END.

Attaching a SQLite checkpointer persists the state snapshot after every super-step
keyed by `thread_id`, enabling pause, crash recovery, and deterministic resume.
