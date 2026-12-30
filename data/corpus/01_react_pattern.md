# The ReAct Pattern

ReAct (Reason + Act) interleaves chain-of-thought reasoning with external tool calls.
Instead of answering purely from parametric memory, the agent emits a thought,
invokes a tool such as search or calculator, observes the returned output, and repeats.

Key benefit: grounding intermediate steps in observations reduces fabricated facts
and makes failures inspectable in an execution trace.

Limitation: unconstrained ReAct loops can spin indefinitely if the model repeats
the same failing tool call without a step budget.
