# Document Chunking Strategies

Retrieval-Augmented Generation (RAG) splits long documents into smaller chunks
before embedding so vector search matches specific passages rather than diluted whole files.

Fixed-size character or token chunking with 10-20% overlap prevents sentences
from being severed at boundaries without losing context.

Too-small chunks lose surrounding definitions; too-large chunks pack unrelated topics
into one embedding and waste context window tokens.
