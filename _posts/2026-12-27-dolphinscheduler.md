---
layout: post
title: "Apache DolphinScheduler Internals: ZooKeeper Registry, Master Slots and the Task State Machine"
description: "Inside Apache DolphinScheduler: ZooKeeper ephemeral nodes for masters and workers, id-modulo command fetching, worker groups and a strict task state machine."
date: 2026-12-27
header-img: "img/post-bg.jpg"
permalink: /dolphinscheduler/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/dolphinscheduler/apache-dolphinscheduler-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Workflow Orchestration]
keywords: Apache DolphinScheduler, ZooKeeper registry, master worker registry, command queue, task instance state machine, worker group, tenancy, DAG scheduling, workflow orchestration
author: "PyShine"
---

A scheduler fails quietly. At 03:00 a master dies with forty workflow instances still marked running, and by morning nobody can say which one still has a worker attached, which one will be retried, and which one starts twice because another master claimed the same command row. The question is never "did the DAG run", it is "who owns this instance, and how long does that ownership survive a crash".

Apache DolphinScheduler answers plainly: no consensus group behind the master role, membership in a registry, work in a database table. A master proves it is alive by holding an ephemeral node, claims work by computing which row ids are its own, and drives each task instance through a status set where every status has one action class.

Every file, symbol and line number below was checked against the tree of `apache/dolphinscheduler` on `dev`: 278 Java files under `dolphinscheduler-master/src/main/java`, 29 under `dolphinscheduler-worker`, 103 under `dolphinscheduler-common`. Where article and code disagree, code wins.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dolphinscheduler/apache-dolphinscheduler-overview-architecture.svg" alt="Apache DolphinScheduler architecture overview: registry and membership with ServerIdentity, master and worker registry clients, master and worker cluster views, master slot manager, command engine, id slot based command fetcher, workflow execution, task state action factory, worker group dispatcher" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>One screen: two ephemeral registry nodes feed cluster views, slots turn that view into an id range, and each claimed command row becomes a workflow execution.</em></p>

Reading the overview from left to right:

- [ServerIdentity, L46](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-common/src/main/java/org/apache/dolphinscheduler/common/model/ServerIdentity.java#L46) defines `matches`, comparing process id, startup time and address, so a restarted process counts as a new member.
- [MasterRegistryClient, L111](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-master/src/main/java/org/apache/dolphinscheduler/server/master/registry/MasterRegistryClient.java#L111) persists that identity as an ephemeral node after removing a stale node.
- [MasterConfig, L140](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-master/src/main/java/org/apache/dolphinscheduler/server/master/config/MasterConfig.java#L140) derives the node path from the registry prefix plus `ip:listenPort`.
- [MasterSlotManager, L62](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-master/src/main/java/org/apache/dolphinscheduler/server/master/cluster/MasterSlotManager.java#L62) sorts healthy masters, finds its own index, and publishes it as the slot alongside the cluster size.
- [IdSlotBasedCommandFetcher, L66](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-master/src/main/java/org/apache/dolphinscheduler/server/master/engine/command/IdSlotBasedCommandFetcher.java#L66) turns the slot window into one query, refusing to query when the slot is invalid.
- [CommandEngine, L133](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-master/src/main/java/org/apache/dolphinscheduler/server/master/engine/command/CommandEngine.java#L133) fetches a batch and fans it out, after an overload check.
- [TaskStateActionFactory, L40](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-master/src/main/java/org/apache/dolphinscheduler/server/master/engine/task/statemachine/TaskStateActionFactory.java#L40) resolves one action bean per status and fails fast when a status has none.
- [WorkerGroupDispatcher, L134](https://github.com/apache/dolphinscheduler/blob/dev/dolphinscheduler-master/src/main/java/org/apache/dolphinscheduler/server/master/engine/task/dispatcher/WorkerGroupDispatcher.java#L134) retries a failed dispatch with a wait growing one second per failure, capped at sixty.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dolphinscheduler/apache-dolphinscheduler-architecture.svg" alt="Apache DolphinScheduler detailed architecture: registry and membership, master slots and command intake with run workflow command handler, workflow engine and DAG with topology visitor and failover, task lifecycle state machine with dispatch and success actions, worker group dispatch with delay queue and weighted load balancer, worker runtime with tenant resolution" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detailed view. Coordination on the left: registry nodes, cluster views, slots, command table. Execution on the right: one state machine per task instance and one dispatcher per worker group.</em></p>

## Registry nodes are the only membership truth

`RegistryNodeType` is a short enum, and its literals are the cluster layout: `Master` maps to `/nodes/master`, `Worker` to `/nodes/worker`, `Api` to `/nodes/api`, plus lock paths such as `/lock/master-failover` and a bookkeeping path `/nodes/failover-finish-nodes`. The `RegistryClient` constructor creates those parents if missing.

Registration is four steps and no negotiation. `MasterRegistryClient.registry` removes whatever sits at the path, writes a serialised `ServerIdentity` as an ephemeral node, then blocks in a one second sleep loop until the node is visible through its own registry view. Workers do the same on `/nodes/worker`. Until the local view sees the node, the process cannot answer discovery.

Failover does not just remove a member. It publishes a marker at `/nodes/failover-finish-nodes/{address}-{startupTime}-{processId}`, and a `SelfFailoverMonitor` checks for its own marker every `max-heartbeat-interval`, ten seconds by default, then stops the process. Embedding startup time and process id is what makes this safe: a replacement on the same host and port gets a different path and cannot inherit its predecessor's fate.

Discovery is duplicated on purpose. `ClusterManager` subscribes to `/nodes/master` and applies the snapshot inside a synchronized block, so no event slips between subscribe and list. `MasterClusters` then fetches a full heartbeat from every peer over RPC every `heartbeat-fetch-interval`, three seconds by default, and compares the reply to the expected identity: watch events give latency, polling gives truth. Workers keep two group maps, one from configuration and one from the database. The model reappears in [etcd](/etcd/), with leases instead of ephemeral nodes.

## Slots turn one table into N queues

There is no broker between the API and the master. Starting a workflow inserts a row into `t_ds_command`, and masters poll that table. Polling would stampede, so `MasterSlotManager` derives an identity from membership: sort the healthy masters, take your index, remember index and count. `IdSlotBasedCommandFetcher` then asks for rows satisfying `(id / idStep) % totalSlot = currentSlotIndex`, ordered by priority and id. With the default `idStep` of one, that is plain id modulo the master count.

Four masters mean each sees roughly a quarter of the table, and no row is handed to two masters on purpose. Adding a master changes the modulus and assignment shifts deterministically, with no rebalancing protocol. Removing one leaves rows unclaimed until the manager recomputes, which is why `checkSlotValid` returns an empty list instead of guessing. The query runs inside a transaction because a primary and replica setup must route the read to the primary. That database is often [PostgreSQL](/postgres/).

`CommandEngine` is named `MasterCommandLoopThread` and is not clever, which is the point. Each pass asks load protection whether the process is busy and sleeps a second if it is. A batch becomes a pool of futures, one per command, each creating the execution, registering the event bus and publishing the start event; the loop joins the batch before fetching more, so a slow command delays the next batch. Failures are graded: a duplicate handler exception is dropped because another master already won the row, and anything else forces the instance to failure and moves the command to the error table.

## The DAG is a graph with a topological visitor

A workflow definition compiles into an execution graph keyed by task name, with predecessor and successor lookups. Scheduling does not walk it by hand: `WorkflowGraphTopologyLogicalVisitor` builds an in-degree map, seeds a queue with the zero in-degree nodes, and decrements successors as it visits them. That is Kahn's algorithm, and it buys a promise the engine relies on: when a task name reaches the queue front, everything it depends on has been visited.

The visitor also scopes itself. `TaskDependType.TASK_ONLY` visits just the start nodes, `TASK_PRE` computes the predecessor closure so a rerun can go backwards, and `TASK_POST` computes the successor closure and visits only that subgraph. This resembles what [Zeebe](/zeebe/) does with its process model, except that DolphinScheduler keeps the graph in the master's heap and reruns a whole instance rather than replaying a command log.

Output reaches the graph through a variable pool merged on success. On failure there is one refinement: if every successor of a failed task is a condition task, the failure does not propagate as a chain failure, because a condition is entitled to be false.

## One action class per task instance status

`TaskExecutionStatus` has ten values: submitted, running, pause, failure, success, need fault tolerance, kill, delay execution, forced success and dispatch. The codes are 0, 1, 3, 6, 7, 8, 9, 12, 13 and 17, gaps included, because rows written by older releases must stay readable. Ten statuses, ten action classes, and a factory that in its constructor iterates every status and demands a matching action, so a missing bean breaks startup rather than production.

The actions share a base class encoding one rule: persist before you apply. `persistTaskInstanceUpdate` copies the instance, applies the change to the copy, writes it, and only then applies the change to the live object, so a failed write leaves memory untouched and the event retryable. A failure also releases any task group slot before the failure is stored, the difference between a stalled queue and a leaking one. The order is fixed: release resources, persist, retry if retries remain, otherwise mark the chain failed.

Terminal states are strict. `TaskSuccessStateAction` throws a mismatched-state exception for any event that is not a start event, and only logs a warning when the state matches but the action is a no-op. That keeps the status column meaningful: a late message from a superseded worker fails loudly instead of overwriting a finished task. The same discipline shows in the failover flag, where only submitted, dispatched, running and delayed instances qualify.

## From a command row to a worker thread

Follow one trigger end to end. The API inserts a row; a master whose slot matches the row id claims it; `CommandEngine` builds an execution on a pool sized at the processor count; the visitor marks the first tasks runnable; each passes through the dispatch action into the dispatcher for its worker group.

Dispatch is per group, not per master. `WorkerGroupDispatcherCoordinator` keeps a map keyed by group name and creates a dispatcher on first use, so an unused group costs nothing. Each dispatcher is a daemon thread named after its group with a delay queue in front of it, so a task that failed to dispatch is re-queued rather than retried in place. The delay grows one second per failure up to sixty, and when the optional dispatch timeout policy is enabled a task waiting longer is marked failed. Choosing a worker inside the group is pluggable: random, round robin, fixed weighted and dynamic weighted.

On the worker, arrival is a thread slot. The exclusive container is built with a fixed pool of `availableProcessors() * 2 + 1` threads, and its dispatch refuses work when every worker thread is assigned, throwing an exception the master reads as a dispatch failure and retries. That refusal is the load signal, and the heartbeat reports thread pool usage, host weight, group name and listen port, so the master can avoid a full worker.

Tenancy sits between dispatch and execution. `TenantUtils` enforces a tenant only when the host allows sudo, and then creates the operating system user if `auto-create-tenant-enabled` is on, which it is by default. The subtle default is the other one: `default-tenant-enabled` ships false, so a task asking for the default tenant fails until an operator enables it, while a task with no tenant runs as the bootstrap OS user. Worker groups live in `t_ds_worker_group` with a name and an address list, and a worker reporting a group absent from the database stays visible through its own config.

## Honest Limits

The database is the queue, and that is a ceiling. With no broker to push, the floor on pickup latency is the one second sleep in the command loop, and the ceiling is how many rows your database can scan per second with a modulo predicate. Partitioning by id spreads load across masters but not across time: a hot workflow definition produces a burst of consecutive ids that one slot consumes in order.

Membership is eventually consistent by construction. A master can be dead while its ephemeral node has not expired, and alive while another master already began failover, which is why the duplicate command exception exists. The slot manager is an assignment, not a lock.

Two worker group sources are one too many. Configuration and the database both claim to define membership, and the code keeps them apart, so editing one and not the other yields a group that behaves differently on different masters.

Dispatch timeout protection is off by default, so a task whose group has no healthy workers waits indefinitely in the delay queue.

Tenant enforcement is conditional in a way that surprises people: the check asks whether sudo is available on the worker host, so one definition can be isolated on one fleet and not another.

Finally, this is not durable execution in the log-replay sense. State is a row, a transition is an update, and recovery is a failover scan of instances owned by a disappeared master. Honest and debuggable, but replay with exactly-once semantics is a different design.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Apache DolphinScheduler Internals: ZooKeeper Registry, Master Slots and the Task State Machine",
  "description": "Inside Apache DolphinScheduler: ZooKeeper ephemeral nodes for masters and workers, id-modulo command fetching, worker groups and a strict task state machine.",
  "datePublished": "2026-12-27",
  "dateModified": "2026-12-27",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "logo": {"@type": "ImageObject", "url": "https://pyshine.com/assets/img/diagrams/dolphinscheduler/apache-dolphinscheduler-overview-architecture.svg"}},
  "image": "https://pyshine.com/assets/img/diagrams/dolphinscheduler/apache-dolphinscheduler-overview-architecture.svg",
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/dolphinscheduler/"},
  "about": ["Apache DolphinScheduler", "ZooKeeper registry", "workflow orchestration", "task instance state machine", "worker groups"],
  "keywords": "Apache DolphinScheduler, ZooKeeper registry, master worker registry, command queue, task instance state machine, worker group, tenancy, DAG"
}
</script>
