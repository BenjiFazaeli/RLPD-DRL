# Issue style guide

This guide defines how we write GitHub issues for this project. It
follows the spirit of the Google developer documentation style guide. An
issue is written well when the assignee can start working after one read.

## Structure

Write the title as one short imperative sentence without a trailing
period, for example "Implement the batched linear layer".

The description has three labeled parts.

1. **Context.** One to three sentences on why the task exists and what it
   builds on.
2. **Task.** The exact work to do, with permalinks to the relevant code.
3. **Done when.** Criteria that anyone on the team can verify, such as
   commands that must pass.

## Permalinks

Link to code with permalinks that pin a full commit hash, never a branch
name. A link that names a branch will point at the wrong lines as soon as
new commits are pushed. On GitHub, press the y key while viewing a file
to pin the URL to the current commit, then click a line number and shift
click another to select a range. A correct permalink has this form.

```
https://github.com/BenjiFazaeli/RLPD-DRL/blob/<full commit hash>/<path>#L<start>-L<end>
```

Open every permalink in a browser before you submit the issue and
confirm that it shows the file and the lines you meant. Link to a commit
itself with its full URL, for example
<https://github.com/BenjiFazaeli/RLPD-DRL/commit/1f763d3e3eb3eafc2a9bbb1b3bfeb6913ba11c65>.

## Language

Write complete sentences that end with periods. Do not use colons,
semicolons, hyphens, or metaphors in prose. Verbatim code, file paths,
URLs, and quoted output are exempt from that rule. Prefer short common
words and the active voice. Every sentence must tell the assignee
something they need in order to do the work. Delete any sentence that
only restates the title or fills space.

## Example

The issue below shows the expected shape and length.

> **Title.** Implement the batched linear layer
>
> **Context.** The learner trains several independent agents in one
> process, so every layer carries a leading member dimension. The
> expected batch shapes are defined in
> [rlpd_fa/types.py at commit 1f763d3](https://github.com/BenjiFazaeli/RLPD-DRL/blob/1f763d3e3eb3eafc2a9bbb1b3bfeb6913ba11c65/rlpd_fa/types.py#L39-L71).
>
> **Task.** Implement `BatchedLinear.__init__` and
> `BatchedLinear.forward` as documented in
> [rlpd_fa/networks.py at commit 1f763d3](https://github.com/BenjiFazaeli/RLPD-DRL/blob/1f763d3e3eb3eafc2a9bbb1b3bfeb6913ba11c65/rlpd_fa/networks.py#L15-L48).
> Initialize each member with Xavier uniform weights and zero biases.
>
> **Done when.** `uv run pytest tests/test_networks.py -q` passes, and
> one test proves that gradients for one member are unaffected by
> another member's inputs.
