# Issue style guide

This guide defines how we write GitHub issues for this project. It
adapts common engineering handbook practice for issue tracking. An issue
is written well when the assignee understands why the work matters and
can verify when it is finished.

## Structure

Write the title as a short noun phrase, for example "Failure labels,
risk model, and classifier metrics". When the issue is blocked, open the
body with a single line naming the blockers, for example "Blocked by
#2." The body then has five sections. Every section heading in an
issue or a pull request is a single word.

1. **Why.** A short paragraph on why the work matters and what fails or
   waits without it. Name the issues that depend on this one.
2. **Deliverables.** A bulleted list of deliverables with permalinks to
   the relevant code. Name this section "Steps" when the work is an
   investigation rather than code.
3. **Criteria.** A task list with checkboxes, one verifiable
   condition per box, so GitHub shows completion progress.
4. **Exclusions.** What the issue deliberately excludes, naming the
   issue where that work belongs.
5. **References.** Links that help the assignee but are not
   deliverables. This section is optional.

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
itself with its full URL.

## Language

Prose outside lists uses complete sentences that end with periods,
without colons, semicolons, hyphens, or metaphors. Abbreviated or
shorthand terms are explained in full the first time they appear in an
issue. First person plural is allowed, since issues coordinate the team.
Items inside bulleted lists and task lists may be fragments and may use
any punctuation. Verbatim code, file paths, URLs, and quoted output are
always exempt.

## Example

Issue [#4](https://github.com/BenjiFazaeli/RLPD-DRL/issues/4) follows
this guide and serves as the living example. The skeleton is as follows.

```markdown
Blocked by #2.

### Why

One short paragraph. What this enables, what breaks without it, which
issues depend on it.

### Deliverables

- Deliverable with a [permalink](https://github.com/BenjiFazaeli/RLPD-DRL/blob/<hash>/<path>#L<start>-L<end>)
- Next deliverable

### Criteria

- [ ] Verifiable condition
- [ ] `uv run pytest -q` passes

### Exclusions

What is excluded, and the issue where it belongs.

### References

- Helpful link
```

## Commits

Every commit that advances an issue gets a one line comment on that
issue, linking the commit by its full URL and explaining the change.
When a body of work ends in a pull request, add one more comment on the
issue linking that pull request.
