# Critic and Reflection Loops

A critic node evaluates a draft answer against explicit criteria such as factual
support, completeness, and citation accuracy before returning output to the user.

If the critic rejects the draft, it returns structured reasons and routes back to the
writer node for targeted revision.

Always cap revision cycles (for example, max 2 revisions) so disagreement between
writer and critic cannot cause an infinite loop or runaway token spend.
