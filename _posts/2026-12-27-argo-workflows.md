---
layout: post
title: "Argo Workflows Internals: The Reconcile Loop, DAG Task Resolution and Executor Sidecars"
description: "Argo Workflows internals: how one reconcile loop edits status.nodes, resolves DAG depends and steps, then builds pods with init, main and wait containers."
date: 2026-12-27
header-img: "img/post-bg.jpg"
permalink: /argo-workflows/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/argo-workflows/argoproj-argo-workflows-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Workflow Orchestration]
keywords: "argo workflows internals, argo workflows controller, kubernetes crd, reconcile loop, dag task depends, steps template, argoexec executor, artifact sidecar, workflow orchestration"
author: "PyShine"
---

You add one line, `depends: "build.Succeeded"`, `build` succeeds, and the next task stays Pending forever. Or a step is skipped by a `when` clause and you cannot tell skipped from never scheduled. Both come from one decision: the controller schedules nothing, it edits a status document.

Argo Workflows is the Argo project's Kubernetes-native workflow engine. This tour follows `main` at commit 8f575eb7ae40, module path `github.com/argoproj/argo-workflows/v4`. `workflow/controller/operator.go` is 4,824 lines, `workflow/controller/controller.go` is 2,000, the type file `pkg/apis/workflow/v1alpha1/workflow_types.go` is 4,636, and `register.go` registers nine kinds at lines 28 to 48, from Workflow to WorkflowAction.

Everything follows from one type. A task is a `NodeStatus` in `status.nodes`, and the controller's only durable write is a status patch. The useful question is never which process started a pod; it is which pass of the loop decided that this node may run.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/argo-workflows/argoproj-argo-workflows-overview-architecture.svg" alt="Argo Workflows overview: Workflow and NodeStatus objects, WorkflowController with its work queue, the operate step, the task Engine with DAGEvaluator and PullOrder, the pod builder, argoexec and the artifact drivers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Twelve boxes: the Workflow object, the queue, one reconcile pass, the task walk and the executor that reports back.</em></p>

Reading the overview from left to right:

- The watched object is [Workflow, L182](https://github.com/argoproj/argo-workflows/blob/main/pkg/apis/workflow/v1alpha1/workflow_types.go#L182), whose status the controller owns.
- Each task is [NodeStatus, L2607](https://github.com/argoproj/argo-workflows/blob/main/pkg/apis/workflow/v1alpha1/workflow_types.go#L2607), keyed by an id that outlives its pod.
- The long-lived process is [WorkflowController, L102](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/controller.go#L102).
- Keys are drained by [processNextItem, L1095](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/controller.go#L1095) under a per-key lock.
- One pass is [operate, L241](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/operator.go#L241): pod sync, walk, phase, one patch.
- Node names come from [reconcileTemplate, L2485](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/operator.go#L2485).
- The walk is [Engine.Execute, L81](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/engine.go#L81), one visit per task.
- Entries are [executeDAG, L14](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/dag.go#L14) and [executeSteps, L197](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/steps.go#L197).
- Pods are built by [podBuilder.build, L418](https://github.com/argoproj/argo-workflows/blob/main/workflow/controller/workflowpod.go#L418).

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/argo-workflows/argoproj-argo-workflows-architecture.svg" alt="Argo Workflows detail diagram: Workflow, Template and NodeStatus types, WorkflowController with newIndexers and processNextItem, operate, reconcileTemplate and podReconciliation, the phase table, Engine with Execute, visit and executeTask, DAGEvaluator, PullOrder, executeDAG and executeSteps, podBuilder build with init containers and Layout, planFor, WorkflowExecutor, InitRole and WaitRole, AgentExecutor, NewDriver and artifact garbage collection" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: thirty-two boxes in six groups, from the queue consumer to the stage lists that let one binary act as init container, wait container or agent.</em></p>

## One Reconcile Loop Owns One Workflow Key

`WorkflowController` at line 102 of `controller.go` keeps a `wfQueue workqueue.TypedRateLimitingInterface[string]` at line 186 and a `workflowKeyLock` built by `syncpkg.NewKeyLock()` at line 316. The lock is the load-bearing half: `processNextItem` at line 1095 pops one key at line 1096, locks it at line 1102 and only then resolves the object from the informer at line 1108, so two workers never reconcile the same workflow at once.

`newIndexers` at line 415 installs eight cache indexes so reads avoid list calls. The update path is dull on purpose: a stale copy of a completed workflow is rejected at line 1130, completed workflows stop being reconciled at line 1153, an object that fails to unpack becomes Failed at line 1163 instead of retrying forever, and every incomplete workflow is queued again 20 minutes out at line 1169, because `workflowResyncPeriod` is `20 * time.Minute` at line 247.

`operate` at line 241 of `operator.go` is the pass itself, and its order is the design: merge defaults at line 264, resolve the artifact repository into status at line 278, snapshot nodes at line 301, merge task results at line 306, drain actions at line 318, collect artifacts only when fulfilled at line 321, take the sync lock at line 341, reconcile pods at line 411, and only then reconcile the entrypoint at line 485. One write follows, `persistUpdates` at line 879.

## A Phase Table Catches the Bad Transitions

`node_phase_sm.go` holds `validTransitions` at line 32, a literal table. From the empty phase a node may go Pending, Running, Skipped, Error, Succeeded, Failed or Omitted. Running may fall back to Pending, listed at line 56 for container sets. The five terminal rows at lines 65 to 69 are empty, and `isValidPhaseTransition` at line 74 accepts only a listed edge.

The most useful row is Omitted, defined at line 31: a depends condition not met, a step group whose every step was omitted, or an item group a hook error stopped before anything started.

The table is enforced. `markNodePhase` refuses an unlisted edge, and the comment at lines 556 to 562 of `operator.go` records the consequence: marking an already fulfilled entry node Error logged "refusing invalid node phase transition" on every reconcile, so an error hook node was added instead. Two paths bypass the table on purpose, documented at lines 16 to 18.

Workflow phases are derived. After the entrypoint returns, `operate` maps it through the table at lines 510 to 518, where Skipped and Omitted both become Succeeded; `markWorkflowPhase` at line 2806 does the write.

## DAG and Steps Are One Walk Over One Task List

`executeDAG` at line 14 of `dag.go` is half validation. The node is initialised Running at line 17, then every task name is checked at lines 43 to 57, because a name built from a parameter was only ever validated as a placeholder and the depends parser splits a resolved name at underscores, so `us_east_1` leaves dependants waiting on a task that cannot exist. `dag.target` is checked at lines 74 to 79, since an unknown target is silently dropped and the DAG would hang. Line 81 then calls `engine.Execute` with `dag.PullOrder`.

`PullOrder` at line 218 of `dag/topology.go` is a depth-first post-order walk from the targets, defaulting to `LeafTaskNames` at line 220 and recursing into dependencies before appending at line 235. Tasks outside every target's ancestry are left out at lines 209 to 211, so they never get a node at all.

`depends` is compiled once. `DAGEvaluator` caches `*vm.Program` values in `exprCache` at `dag/argo.go` line 39, and `evalBool` at line 48 calls `expr.Compile` only on a miss. `evaluateDependsReadiness` at line 83 returns waiting while a dependency has no node at line 99 or still has hooks running at line 104, so an expression never sees an unfinished dependency.

Steps reuse the machinery. `StepAdapter` at line 15 of `steps.go` presents a `WorkflowStep` as a `dag.Task` through a `DAGTask` body at line 105, names are `[group].name` from `stepTaskNameFor` at line 28, and `executeSteps` at line 197 makes each step depend on the previous group at line 214, keeping order across an empty group at lines 227 to 232.

Both meet `Engine.Execute` at line 81 of `engine.go`: build the evaluator at line 82, clear stale retries at line 84, finish completed tasks at line 85, then one walk that evaluates at line 103, visits at line 107, drives hooks at line 111 and finalizes at line 114. Lines 71 to 73 state the invariant, one visit per task per reconcile. `visit` at line 125 turns an evaluation error into a terminal error node at line 136, an unrunnable task into an Omitted node at line 147, and everything else into `executeTask` at line 153.

## From a Template to a Pod With Three Containers

The path is four calls: `executeTask` at line 803, `createDesiredTask` at line 962, `desiredTask` at line 1010, and `createWorkflowPod` at line 356, which delegates to a `podBuilder` from line 254 and `build` at line 418.

The metadata is what operators query. Pod names come from `GeneratePodName` at line 456, so a prefix search on the workflow name works. Lines 458 to 461 set the workflow label and `LabelKeyCompleted` to the string `"false"`, which is how unfinished workflows find their pods. The node name and id are annotations at lines 462 to 465, `RestartPolicyNever` at line 471, the status finalizer at line 481, and a default container annotation at line 537 so `kubectl logs` lands on `main`.

Order is deliberate at lines 522 to 525: kubelet starts containers in list order, and in the shared-process-namespace case the wait container must start before main to see its PID and root filesystem. Names are constants in `workflow/common/common.go`: `main`, `init`, `wait`, an `init-artifact-` prefix for plugin containers, and `worker` for pool pods.

Which containers exist is a `Layout`, four of them at `plan.go` lines 13 to 27: legacy, where init prepares, main runs under the emissary and wait collects; init-less, where a supervisor prepares and collects while main waits for a ready marker; agent, where HTTP and plugin templates need no containers; and pool, where a worker prepares for a looping main. `newInitContainers` at line 1006 builds the standard init container plus one per artifact plugin.

The plan is three slices. `planFor` at lines 60 to 65 sets Prepare to `installArgoexec`, `stageFiles`, `loadArtifacts`; Run to `initializeOutput`, `waitMain`; Collect to `captureScriptResult`, `saveParameters`, `saveArtifacts`, `saveLogs`, `reportOutputs`. Line 72 swaps Prepare for `writeTemplate` plus a `Parallel` load when init-less, and line 78 reduces Collect to `reportLogs` for a Resource template. `roles.go` maps containers onto slices: `InitRole` at line 18, `WaitRole` at line 36, and `SupervisorRole` at line 50, which heartbeats a status marker at line 63 so main can tell a slow supervisor from a dead one.

## Artifacts Move Outside the Main Container

`NewDriver` at line 31 of `workflow/artifacts/artifacts.go` wraps a driver in logging at line 36, and `newDriver` at line 39 dispatches on the location: S3 at line 40, HTTP at line 123, git at line 185, Artifactory at line 215, HDFS at line 231, raw at line 234, OSS at line 238, GCS at line 265, Azure at line 279, plugin at line 298, and `ErrUnsupportedDriver` at line 308.

Secrets come through the resource interface, not the pod spec: the S3 branch reads key, secret and session token with `ri.GetSecret` at lines 51 to 70, and the HTTP branch wraps its client in OpenTelemetry at line 182. `WorkflowExecutor` at line 122 of `executor.go` is documented at lines 120 to 121 as the program that runs as the init or wait container, and the stages call `LoadArtifactsWithoutPlugins` at line 425, `SaveArtifacts` at line 630, `SaveLogs` at line 971 and `ReportOutputs` at line 1185.

Results travel back separately: the executor writes a task result and `operator.go` merges it at line 306 before the walk, which is how a node completes in the pass its result arrives. Cleanup belongs to the controller, which calls `garbageCollectArtifacts` only at line 321. HTTP and plugin templates skip pods entirely: `AgentExecutor` at line 34 of `agent.go` takes tasks from a `WorkflowTaskSet` and runs them through `processTask` at line 339.

## Honest Limits

Everything lives in `status.nodes`, and `persistWorkflowSizeLimitErr` at line 1015 of `operator.go` exists because a wide enough fan-out produces a status object the API server rejects. That becomes a Failed workflow, not a retry.

One writer per key is correctness and a throughput cap: a workflow with thousands of nodes is reconciled one pass at a time, and reads come from a cache that is stale by design, with the 20 minute resync at line 247 as the only second chance.

The phase table is incomplete by intent. Two paths bypass it, as lines 16 to 18 admit, and `markNodePhase` lets an unfilled node move to Error from any phase, so a pod's result can replace the controller's choice.

Evaluation repeats. The `finished` cache exists for the reason given at lines 35 to 39 of `engine.go`: without it a chain of n tasks costs n squared template resolutions. With it the walk is linear but still runs on every reconcile of an unfinished workflow.

The scope is one namespace and one order. Templates resolve in the workflow's namespace or as cluster templates, artifacts go through one repository resolved at line 278, and steps and DAG tasks are walked depth-first rather than scheduled in parallel rounds. For the object model underneath, read [Kubernetes](/kubernetes/); for the sibling controller that syncs manifests instead of running workloads, read [Argo CD](/argo-cd/); and for durable execution that keeps state outside the object, read [Temporal](/temporal/).

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Argo Workflows Internals: The Reconcile Loop, DAG Task Resolution and Executor Sidecars",
  "description": "Argo Workflows internals: how one reconcile loop edits status.nodes, resolves DAG depends and steps, then builds pods with init, main and wait containers.",
  "datePublished": "2026-12-27",
  "dateModified": "2026-12-27",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "keywords": "argo workflows internals, argo workflows controller, kubernetes crd, reconcile loop, dag task depends, steps template, argoexec executor, artifact sidecar, workflow orchestration",
  "mainEntityOfPage": "https://pyshine.com/argo-workflows/"
}
</script>
