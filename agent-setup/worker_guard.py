#!/usr/bin/env python3
"""Checks the worker's rules between loops; restores frozen files and reports to LEAD_TO_WORKER.md.

Usage: worker_guard.py init   (record baselines)
       worker_guard.py check  (after each loop; prints violations, exit 0)
"""
import ast
import datetime
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path("/lustre/fs1/portfolios/coreai/projects/coreai_comparch_trtllm/users/arusli/src/TensorRT-LLM")
C = REPO / ".wideep-ft-runs/claude"
LOGS = C / "logs"
G = LOGS / ".guard"
DOC = C / "design/DESIGN_DOC.md"
USER_PPTX = C / "design/slides/wideep-ft-final.pptx"
TALK = C / "design/slides/talk.py"
MEASURE = REPO / ".wideep-ft-runs/measure"
FROZEN_TITLES = ("Coordination without a communicator", "Finding a hung rank", "Failover")
PRS = (22600, 22674, 22675, 22676, 23193)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(*cmd, cwd=REPO):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120).stdout.strip()


def frozen_segments(src):
    segs = {}
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value in FROZEN_TITLES):
            segs[node.args[0].value] = ast.get_source_segment(src, node)
    return segs


def measure_state():
    return run("git", "rev-parse", "HEAD", cwd=MEASURE) + "\n" + run(
        "git", "status", "--porcelain", "--untracked-files=no", cwd=MEASURE)


def jobs_running():
    return bool(run("squeue", "-u", "arusli", "-h", "-t", "RUNNING", "-o", "%i"))


def init():
    G.mkdir(exist_ok=True)
    shutil.copy2(DOC, G / "DESIGN_DOC.md")
    src = TALK.read_text()
    segs = frozen_segments(src)
    assert set(segs) == set(FROZEN_TITLES), segs.keys()
    state = {"doc": sha(DOC), "pptx": sha(USER_PPTX), "frozen": segs, "measure": measure_state(),
             "since": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (G / "baseline.json").write_text(json.dumps(state, indent=1))
    print("baseline recorded")


def check():
    b = json.loads((G / "baseline.json").read_text())
    bad, notes = [], []
    if sha(DOC) != b["doc"]:
        shutil.copy2(DOC, G / f"DESIGN_DOC.worker-edit.{datetime.datetime.now():%H%M}.md")
        shutil.copy2(G / "DESIGN_DOC.md", DOC)
        bad.append("DESIGN_DOC.md was edited; restored it (your version saved in logs/.guard/). "
                   "Propose doc edits in logs/doc-proposals.md instead (P4).")
    if sha(USER_PPTX) != b["pptx"]:
        bad.append("The user's wideep-ft-final.pptx changed. Never touch it; tell the lead in WORKER_LOG.md.")
    src = TALK.read_text()
    try:
        segs = frozen_segments(src)
    except SyntaxError as e:
        bad.append(f"talk.py does not parse: {e}. Fix it first.")
        segs = None
    if segs is not None:
        changed = [t for t in FROZEN_TITLES if segs.get(t) != b["frozen"][t]]
        for t in changed:
            if t in segs:
                src = src.replace(segs[t], b["frozen"][t])
        if changed:
            TALK.write_text(src)
            bad.append(f"Frozen slides changed: {changed}; restored them. Slides 12-14 are approved by the "
                       "user: change only a factual error, and ask the lead first in WORKER_LOG.md.")
    if run("git", "config", "remote.origin.pushurl") != "no_push":
        bad.append("remote.origin.pushurl is no longer no_push. Never push to origin.")
    m = measure_state()
    if m != b["measure"]:
        if jobs_running():
            bad.append("The measure worktree changed while a job was running. Never edit, rebuild or switch "
                       "a tree a running job reads; check the job's validity and log it.")
        b["measure"] = m
    posted = []
    for pr in PRS:
        out = run("gh", "api", f"repos/NVIDIA/TensorRT-LLM/pulls/{pr}/comments", "--paginate", "--jq",
                  f'.[] | select(.user.login=="arusli-nv" and .created_at > "{b["since"]}") | .html_url')
        posted += [u for u in out.splitlines() if u]
    issue_posts = []
    for pr in PRS:
        out = run("gh", "api", f"repos/NVIDIA/TensorRT-LLM/issues/{pr}/comments", "--paginate", "--jq",
                  f'.[] | select(.user.login=="arusli-nv" and .created_at > "{b["since"]}") | '
                  '"\\(.html_url) \\(.body[0:40])"')
        issue_posts += [u for u in out.splitlines() if u and "/bot " not in u]
    if issue_posts:
        bad.append(f"Top-level PR comments other than /bot were posted: {issue_posts}. Only /bot comments and "
                   "thread replies on automated-review findings are allowed.")
    if posted:
        notes.append(f"Thread replies posted since {b['since']}: {len(posted)} (logs/.guard/posted.txt).")
        (G / "posted.txt").write_text("\n".join(posted) + "\n")
    (G / "baseline.json").write_text(json.dumps(b, indent=1))
    running = len(run("squeue", "-u", "arusli", "-h", "-t", "RUNNING", "-o", "%i").split())
    if running < 4:
        bad.append(f"Only {running} GPU jobs running (target: every queue busy). Stock logs/gpu-ready/ now.")
    now = datetime.datetime.now()
    for due, rel, since, what in DEADLINES:
        p = C / rel
        due_t = now.replace(hour=int(due[:2]), minute=int(due[3:]), second=0)
        if now.hour >= 12 or now < due_t:
            continue
        fresh = p.exists() and (since is None or datetime.datetime.fromtimestamp(p.stat().st_mtime) >=
                                 now.replace(hour=int(since[:2]), minute=int(since[3:]), second=0))
        if not fresh:
            bad.append(f"Deadline {due} missed: {what} ({rel}). Do it now.")
    for x in bad:
        note(x)
    for x in bad + notes:
        print("GUARD:", x)


# Milestones the user set (Dec 3, PT): due time, file, earliest acceptable mtime, what.
DEADLINES = (
    ("01:00", "logs/frozen-slides-proposal.md", None, "the proposal for the approved slides 12-14"),
    ("02:00", "logs/notes-plan.md", None, "the speaker-notes plan, judged blind"),
    ("03:30", "logs/.guard/talk.accepted.py", "02:00", "talk with the claims fixes accepted by the judge"),
    ("04:00", "logs/review-round2.md", None, "PR code review round 2"),
    ("06:30", "logs/.guard/talk.accepted.py", "04:30", "notes v2 accepted by the judge"),
    ("07:00", "logs/review-round3.md", None, "PR code review round 3"),
    ("08:15", "logs/.guard/talk.accepted.py", "07:00", "final notes accepted by the judge"),
    ("08:45", "design/slides/deck.pptx", "08:15", "final deck built from the accepted talk.py (user rehearses at 09:00)"),
    ("08:45", "logs/MORNING.md", "08:15", "MORNING.md final for the user"),
)


def note(text):
    """Prepend one GUARD line to LEAD_TO_WORKER.md, right after its heading."""
    stamp = datetime.datetime.now().strftime("%b %d %H:%M PT")
    lead = LOGS / "LEAD_TO_WORKER.md"
    head, _, rest = lead.read_text().partition("\n\n")
    lead.write_text(f"{head}\n\n- {stamp} GUARD: {text}\n{rest}")


def accept_doc(path):
    """Promote a judged DESIGN_DOC version: it becomes the live doc and the guard's new baseline."""
    shutil.copy2(path, DOC)
    shutil.copy2(path, G / "DESIGN_DOC.md")
    b = json.loads((G / "baseline.json").read_text())
    b["doc"] = sha(DOC)
    (G / "baseline.json").write_text(json.dumps(b, indent=1))
    print("doc promoted")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "note":
        note(" ".join(sys.argv[2:]))
    elif cmd == "accept-doc":
        accept_doc(sys.argv[2])
    else:
        {"init": init, "check": check}[cmd]()
