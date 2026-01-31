def context_diff(old_ctx, new_ctx):
    added = {}
    removed = {}
    modified = {}

    for k in new_ctx:
        if k not in old_ctx:
            added[k] = new_ctx[k]
        elif old_ctx[k] != new_ctx[k]:
            modified[k] = {"from": old_ctx[k], "to": new_ctx[k]}

    for k in old_ctx:
        if k not in new_ctx:
            removed[k] = old_ctx[k]

    return {
        "added": added,
        "removed": removed,
        "modified": modified
    }