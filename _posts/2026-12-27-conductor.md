---
layout: post
title: "Conductor Internals: How Netflix's Java Engine Decides Workflow Tasks"
description: "Inside Netflix Conductor's Java core: the recursive decide loop, nine task statuses, Redis-backed priority queues, and semaphore-capped system task workers."
date: 2026-12-27
header-img: "img/post-bg.jpg"
permalink: /conductor/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/conductor/netflix-conductor-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Workflow Orchestration]
keywords: [Netflix Conductor, workflow orchestration, decider loop, Java Spring, Redis queues, task state machine, durable execution, microservices]
author: "PyShine"
---

The first production bug you hit with a workflow engine is never a badly drawn graph. It is a workflow sitting at `SCHEDULED` for forty minutes while every dashboard stays green, and nobody can say which component was supposed to move it forward.

Netflix Conductor made that movement explicit. Workflows are records in a store, tasks are records in a store, and every nudge between them is a queue message carrying an id and nothing else. The engine is a Java 17 Spring application spread across 22 Gradle modules, with the state machine concentrated in `conductor-core` and the queue and storage contracts behind two interfaces.

This tour follows one workflow through that machinery: how the decider turns task state into a decision, why the task model needs nine statuses, what travels through Redis, and where the design assumes the queue is the only source of truth. Every file and line below was read from the repository at commit `548f386c2c6c` on `main`.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/conductor/netflix-conductor-overview-architecture.svg" alt="Conductor architecture: REST controllers feed WorkflowExecutor, which calls DeciderService and task mappers, persists through ExecutionDAOFacade, and coordinates queue-based system task workers and workflow sweepers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Five moving parts of a running workflow: HTTP entry, the decider, the system task workers, the sweepers that resurrect stalled workflows, and the queue and storage layer underneath.</em></p>

Reading the overview from left to right:

- [WorkflowResource, L66](https://github.com/Netflix/conductor/blob/main/rest/src/main/java/com/netflix/conductor/rest/controllers/WorkflowResource.java#L66) accepts a workflow name and an input map, then hands off. It holds no state.
- [WorkflowExecutor, L1037](https://github.com/Netflix/conductor/blob/main/core/src/main/java/com/netflix/conductor/core/execution/WorkflowExecutor.java#L1037) is `decideWithLock`: every state change for a workflow id funnels through a distributed lock.
- [DeciderService, L89](https://github.com/Netflix/conductor/blob/main/core/src/main/java/com/netflix/conductor/core/execution/DeciderService.java#L89) is `decide`, which writes nothing and returns a `DeciderOutcome` instead.
- [TaskMapper, L24](https://github.com/Netflix/conductor/blob/main/core/src/main/java/com/netflix/conductor/core/execution/mapper/TaskMapper.java#L24) turns one workflow task definition into one or more runnable tasks.
- [SystemTaskRegistry, L50](https://github.com/Netflix/conductor/blob/main/core/src/main/java/com/netflix/conductor/core/execution/tasks/SystemTaskRegistry.java#L50) answers `isSystemTask`, the inline or background fork.
- [SystemTaskWorker, L111](https://github.com/Netflix/conductor/blob/main/core/src/main/java/com/netflix/conductor/core/execution/tasks/SystemTaskWorker.java#L111) pops task ids under a semaphore budget, one thread per task type.
- [DynoQueueDAO, L95](https://github.com/Netflix/conductor/blob/main/redis-persistence/src/main/java/com/netflix/conductor/redis/dao/DynoQueueDAO.java#L95) is the only queue implementation in the tree.
- [WorkflowReconciler, L70](https://github.com/Netflix/conductor/blob/main/core/src/main/java/com/netflix/conductor/core/reconciliation/WorkflowReconciler.java#L70) polls `_deciderQueue` so untouched workflows still get evaluated.
- [ExecutionDAOFacade, L494](https://github.com/Netflix/conductor/blob/main/core/src/main/java/com/netflix/conductor/core/dal/ExecutionDAOFacade.java#L494) is the write path: timestamp, externalize, persist, index.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/conductor/netflix-conductor-architecture.svg" alt="Detailed Conductor class map: REST layer, WorkflowExecutor and DeciderService with task mappers and system tasks, polling workers with semaphores, reconciler and sweeper, DAO abstractions, and the Redis implementation with key namespacing" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The same system with class names exposed. Dashed edges are interface boundaries; clicking a node jumps to its source file.</em></p>

## What the decider actually decides

`WorkflowExecutor.decide` is short for how much it does, and its most important line is a self-call: line 1108 is `return decide(workflow);`. There is no scheduler epoch and no batch of workflows. One workflow is evaluated until it reaches a fixpoint inside a single lock acquisition.

A pass runs in a fixed order. A terminal workflow cancels remaining tasks and returns. Sub-workflow bookkeeping is repaired by `adjustStateIfSubWorkflowChanged`, which flips failed JOIN tasks back to `IN_PROGRESS` so they can be reconsidered. Then `deciderService.decide(workflow)` returns a `DeciderOutcome`: tasks to schedule, tasks to update, an `isComplete` flag, and an optional terminate task. The executor deduplicates the new tasks against existing ones, calls `scheduleTask`, and walks what it just built. Non-async system tasks in a non-terminal state are executed inline in the caller thread, which is how DECISION, FORK, JOIN and SWITCH advance without a queue round trip.

`DeciderService.decide` is the reverse view. It filters the task list to the unprocessed set, meaning not `SKIPPED` and not already marked executed. An empty set is the new-workflow case, so it calls `startWorkflow` to materialise the first batch. Everything else is evaluation: check the workflow timeout, exit early on `PAUSED`, apply the retry policy per pending task, mark newly terminal tasks executed, and ask `getNextTask` what follows. Candidates live in a `LinkedHashMap` keyed by reference task name, so nothing is queued twice in one pass, and a pass is complete when nothing is schedulable and `checkForWorkflowCompletion` agrees.

Type dispatch lives in 25 files under `core/execution/mapper`: one `TaskMapper` interface, one context object, and 23 concrete mappers. A mapper is a pure function from a definition to a list of candidate tasks, which is why one decider can expand a FORK into eleven branches and a HUMAN task into exactly one.

## Nine task statuses, three booleans

`TaskModel.Status` at line 33 declares nine constants, each constructed with terminal, successful and retriable flags. The table is the whole model.

| Status | terminal | successful | retriable |
| --- | --- | --- | --- |
| IN_PROGRESS | false | true | true |
| CANCELED | true | false | false |
| FAILED | true | false | true |
| FAILED_WITH_TERMINAL_ERROR | true | false | false |
| COMPLETED | true | true | true |
| COMPLETED_WITH_ERRORS | true | true | true |
| SCHEDULED | false | true | true |
| TIMED_OUT | true | false | true |
| SKIPPED | true | true | false |

Two rows explain most engine behaviour. `IN_PROGRESS` is marked successful, so `isSuccessful()` means "not failed" rather than "finished well", and the retry branch literally tests its negation. `FAILED_WITH_TERMINAL_ERROR` is the only failed status that is not retriable, the escape hatch for a task that would fail identically forever. The workflow enum is smaller: `RUNNING`, `COMPLETED`, `FAILED`, `TIMED_OUT`, `TERMINATED` and `PAUSED`, where `PAUSED` is neither terminal nor successful and therefore short-circuits the decider without ending anything.

Transitions happen in `WorkflowExecutor.updateTask` from line 707. Two guards come first: a terminal task means a duplicate update, so the id is removed from its queue and the call returns; a terminal workflow means a stale update, and the same removal happens. For live updates, an `IN_PROGRESS` result from a worker task is rewritten to `SCHEDULED` so poll timeout accounting restarts, while system tasks keep their status. After persisting, the method calls `decide(workflowId)` unless `isLazyEvaluateWorkflow` says no progress is possible yet.

## Queues carry ids, never payloads

`QueueDAO` declares 18 methods, three of them default: three `push` overloads, two `pushIfNotExists`, `pop`, `pollMessages`, `remove`, `getSize`, `ack`, `setUnackTimeout`, `flush`, two introspection calls, `processUnacks`, `resetOffsetTime`, `postpone` and `containsMessage`. None accepts a payload. Everything is a queue name, an id, and a delay in seconds or a priority between 0 and 99, a range `DynoQueueDAO` enforces before the message is written.

The special queue is the constant `_deciderQueue` from `Utils` line 25. Two producers write to it: `ExecutionDAOFacade.createWorkflow` pushes right after the workflow is stored, and `WorkflowExecutor` re-pushes a parent workflow with an expedited priority of 10 when a sub-workflow finishes. One consumer drains it, the reconciler on a fixed delay of 500 milliseconds, popping up to `sweeperThreadCount` ids, twice the processor count by default, with a 2000 millisecond long poll.

Task queues reuse the shape with a different key. `QueueUtils.getQueueName(task)` derives the name from task type plus domain, which is how one noisy task type gets its own queue. `addTaskToQueue` pushes the task id with the workflow priority, and when `callbackAfterSeconds` is set it becomes the message delay, so a retried task waits without occupying a worker.

The ack contract is where distributed systems usually get hurt, and Conductor uses leases for the worst case. A worker pops an id, the engine acknowledges it, and the task is expected back through `updateTask`. When it is not, `WorkflowSweeper.sweep` re-decides the workflow and sets a new unack timeout on the `_deciderQueue` message instead of acknowledging it, so the workflow is revisited later with no cron entry anywhere. The postponement comes from the first blocking task: a WAIT with no timeout gets the default offset, a WAIT with a deadline gets the remaining delta, a HUMAN gets the offset, a SCHEDULED task with a poll timeout gets that plus a second. The default offset is 30 seconds and is jittered by one third either way, so a fleet restarting together does not re-evaluate the same workflow in lockstep.

One asymmetry is worth knowing before you write a backend. `processUnacks` is a default no-op on the interface and `containsMessage` throws unless it is overridden, so lease behaviour belongs to the queue implementation rather than to the decider. `DynoQueueDAO` overrides both, which is why the sweeper can rely on them at all.

## From a REST call to a retried task

Following one request from the outside in shows why each piece exists.

1. `POST /workflow/{name}` reaches `WorkflowResource` and is validated into a `StartWorkflowRequest`; `StartWorkflowOperation` guards the concurrency limit before anything is created.
2. `WorkflowExecutor.startWorkflow` builds a `WorkflowModel`, then `ExecutionDAOFacade.createWorkflow` persists it and pushes the id onto `_deciderQueue` with the workflow priority and an initial delay equal to the workflow offset.
3. The reconciler pops the id, the sweeper loads the model with tasks, and `decideWithLock` acquires the lock: a 60 second lease and a 500 millisecond acquisition timeout by default.
4. `DeciderService` finds no unprocessed tasks, calls `startWorkflow`, and the first definitions are mapped to task models. `scheduleTask` deduplicates, `createTasks` writes, and each id goes to its queue.
5. A worker task waits until `task/poll`. The payload is never in the queue; the worker reads the task body from storage and posts a result.
6. `updateTask` persists the transition, removes the id when the task is terminal, and calls `decide` again. The next batch is created and the cycle repeats.
7. A retriable failure is rescheduled with an incremented retry count and a delay from the retry policy, and the original is marked retried so it never runs twice.

Defaults live in `ConductorProperties` and are tighter than most people assume: twice the processor count in system task threads, a 50 millisecond poll interval, a 1000 millisecond initial delay, one thread for each isolated task queue, and 60 seconds of postponement when a task is rate limited or over its in-progress limit.

Storage side, the [Redis](/redis/) implementation is a key namespace problem more than an algorithm problem. `BaseDynoDAO.nsKey` joins prefix, stack, domain and logical bucket with dots, and the buckets are constants such as `WORKFLOW`, `TASK`, `SCHEDULED_TASKS`, `IN_PROGRESS_TASKS` and `PENDING_WORKFLOWS`. A scheduled task is a hash field whose name is the reference task name concatenated with the retry count, so an attempt cannot collide with its predecessor. Indexing is skipped when async indexing is enabled, since the index is rebuilt on terminal state.

## Honest Limits

The first limit is a documentation trap. `docker/server/config/config-postgres.properties` sets `conductor.db.type=postgres`, yet no Postgres persistence module exists in this build: `settings.gradle` lists `redis-persistence`, `cassandra-persistence` and `es6-persistence`, and `server/build.gradle` depends on exactly those. If you need a relational store such as [Postgres](/postgres/), you are writing an `ExecutionDAO`, not flipping a flag.

The second is that the queue contract has one implementation. `DynoQueueDAO` is the only class implementing `QueueDAO`, gated on the Redis condition, and the choices are a standalone, sentinel or cluster Redis, a Dynomite cluster, or the in-memory mock behind `conductor.db.type=memory`. There is no Kafka queue. If your platform preference is a Kubernetes-native controller that reconciles pods instead of polling queues, [Argo Workflows](/argo-workflows/) is the closer comparison.

Third, `isSuccessful()` means "not failed", so treating it as "completed successfully" will misclassify `IN_PROGRESS` and `SCHEDULED` tasks in any code you add.

Fourth, the decider recurses with no depth cap and holds the workflow lock through every level. `WorkflowExecutor` is also 82 KB with more than thirty distinct branches, so the blast radius of a change in `scheduleTask` is large.

Fifth, the unack heuristic knows four task shapes: WAIT, HUMAN, SCHEDULED with a poll timeout, and anything with a response timeout. A workflow blocked on something else waits for the default offset. Finally, retention is caller-driven, because workflow and task keys only get a TTL when a workflow is removed with an expiry argument.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Conductor Internals: How Netflix's Java Engine Decides Workflow Tasks",
  "description": "Inside Netflix Conductor's Java core: the recursive decide loop, nine task statuses, Redis-backed priority queues, and semaphore-capped system task workers.",
  "datePublished": "2026-12-27",
  "dateModified": "2026-12-27",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "mainEntityOfPage": "https://pyshine.com/conductor/",
  "about": { "@type": "SoftwareSourceCode", "name": "Netflix Conductor", "codeRepository": "https://github.com/Netflix/conductor" }
}
</script>
