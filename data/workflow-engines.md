# Durable Workflow Engines

A workflow engine runs long business processes, such as processing an
order or onboarding a customer, as a sequence of steps. The engine, not
the application code, keeps track of which steps have finished, so a
process can run for minutes or for months.

## Durable Execution

The engine records an event history: every step that starts, completes
or fails is written to a database. If the worker running a process
crashes, another worker replays the history and continues from the last
completed step instead of starting over. This property is called durable
execution.

Because a step may run again after a crash or a timeout, steps that touch
the outside world should be idempotent: running them twice must have the
same effect as running them once. A common technique is to send a unique
request key with every payment or email, so the receiving system can
ignore duplicates.

## Retries and Timers

Failed steps are retried automatically. Retries usually wait longer after
each failure (exponential backoff), so a struggling downstream service
gets time to recover instead of being flooded with requests. A maximum
number of attempts stops a step that will never succeed.

Timers let a process sleep for hours or days without holding a thread,
and signals let an outside event, such as a manager clicking an approve
button, wake a waiting process and pass it data.

## DAGs and State Machines

Batch schedulers often describe a pipeline as a DAG (directed acyclic
graph), where each task runs once after its upstream tasks succeed and no
cycles are allowed. Long-running business processes are often modelled as
state machines instead, where the process moves between named states and
may return to an earlier state, for example from "under review" back to
"draft".
