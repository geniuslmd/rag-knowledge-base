# LangGraph in Brief

LangGraph is a library for building stateful, multi-step agent
applications as graphs. Where a simple chain runs steps in a fixed order,
a LangGraph application can branch, loop, pause for human input, and
resume — which makes it a good fit for agents that need control flow
rather than a straight line.

## Core Building Blocks

An application is built around a **StateGraph**. The graph holds a shared
**state** object (often a typed dictionary or a Pydantic model). Each
step of work is a **node**: an ordinary Python function that reads the
state and returns a partial update. **Edges** connect nodes and decide
what runs next; conditional edges choose the next node based on the
current state, which is how routing and loops are expressed. A compiled
graph is invoked with an initial state and runs until it reaches the END
node.

Reducers control how node updates are merged into the state. For
example, a message list typically uses an append reducer so each node
adds messages instead of overwriting them, while a simple counter field
might use the default replace behavior.

## Checkpointing and Memory

LangGraph separates the graph logic from persistence through
**checkpointers**. A checkpointer saves the state after each step under a
thread ID. This gives an application three abilities: it can resume after
a crash, it can keep a conversation history per thread, and it can
support human-in-the-loop flows where execution pauses, a person edits
or approves the state, and the graph continues from exactly where it
stopped. An in-memory checkpointer is convenient for tests; production
systems use a database-backed one.

## LangGraph and LangChain Agents

In LangChain 1.x, the high-level `create_agent` helper is built on top of
LangGraph: simple agents use the helper, while complex orchestration —
custom branching, parallel workers, explicit state machines — drops down
to LangGraph directly. The two are layers of one stack, not competitors.
