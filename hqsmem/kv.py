def apply_memory_decision(entries, entry_ids, new_entry, decision,
                          protected_entry_ids=()):
    """Apply one SMem decision to the aligned per-object feature-frame lists."""
    if len(entries) != len(entry_ids):
        raise ValueError("memory entries and entry IDs must remain aligned")

    action = decision["action"]
    entry_id = decision["entry_id"]
    evicted_entry_id = decision.get("evicted_entry_id")

    if action in ("invalid_descriptor", "protected_capacity"):
        return False

    if action == "replace":
        try:
            index = entry_ids.index(entry_id)
        except ValueError as exc:
            raise RuntimeError(
                f"SMem replacement references missing K/V entry {entry_id}"
            ) from exc
        entries[index] = new_entry
        return True

    if action == "evict_append":
        if evicted_entry_id in protected_entry_ids:
            raise RuntimeError("SMem attempted to evict a protected reference K/V entry")
        try:
            index = entry_ids.index(evicted_entry_id)
        except ValueError as exc:
            raise RuntimeError(
                f"SMem eviction references missing K/V entry {evicted_entry_id}"
            ) from exc
        del entries[index]
        del entry_ids[index]
    elif action != "append":
        raise ValueError(f"unsupported SMem memory action: {action}")

    if entry_id in entry_ids:
        raise RuntimeError(f"SMem attempted to duplicate K/V entry {entry_id}")
    entries.insert(0, new_entry)
    entry_ids.insert(0, entry_id)
    return True
