"""Remove this project's Hugging Face downloads, including the shared content store some caches use
(hub/blobs/xx/<hash>, reached through two levels of symlinks). A shared blob is deleted only if no KEPT
repo folder links to it. Preview by default; --yes deletes.

    python3 scripts/hf_project_cleanup.py HUB_DIR repo_folder_name [...] [--yes]
"""
import os, sys, shutil


def targets(folder):
    """Real files a repo folder's links resolve to (any depth), plus regular files inside it."""
    out = set()
    for root, dirs, files in os.walk(folder):
        for f in files + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
            p = os.path.join(root, f)
            out.add(os.path.realpath(p))
    return out


def main():
    args = [a for a in sys.argv[1:] if a != "--yes"]; yes = "--yes" in sys.argv
    hub, names = os.path.realpath(args[0]), set(args[1:])
    folders = [d for d in os.listdir(hub) if d.startswith(("models--", "datasets--"))]
    drop = [d for d in folders if d in names]; keep = [d for d in folders if d not in names]
    kept_refs = set().union(*[targets(os.path.join(hub, d)) for d in keep]) if keep else set()
    shared = os.path.join(hub, "blobs")
    total = 0; plan = []
    for d in drop:
        p = os.path.join(hub, d)
        excl = {t for t in targets(p) if t.startswith(shared + os.sep) and t not in kept_refs and os.path.isfile(t)}
        inside = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs
                     if not os.path.islink(os.path.join(r, f)))
        size = sum(os.path.getsize(t) for t in excl) + inside
        total += size; plan.append((d, p, excl, size))
        print(f"{size / 2**20:10.1f} MB  {d}  ({len(excl)} shared blobs)")
    print(f"TOTAL {total / 2**30:.2f} GB from {len(drop)} folders; keeping {len(keep)} folders: {sorted(keep)}")
    if not yes:
        print("(preview only)"); return
    for d, p, excl, _ in plan:
        for t in excl:
            if os.path.exists(t):  # a blob can be shared by two dropped folders
                os.remove(t)
        shutil.rmtree(p)
    print("deleted")


if __name__ == "__main__":
    main()
