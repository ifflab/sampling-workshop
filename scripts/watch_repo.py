#!/usr/bin/env python3
"""Poll a GitHub repository via GraphQL every N seconds until state changes.

Implements the waiting loop described in README section 3.7:
sends one GraphQL query on a fixed interval (default: 10 s) for open issues
and pull requests (reactions, latest comments, last edit, last commit, and
default branch head) and exits as soon as the state changes or the query fails.

Requires: Python 3.8+ (stdlib only) and an authenticated `gh` CLI.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_OWNER = "ifflab"
DEFAULT_NAME = "sampling-workshop"
DEFAULT_STATE_FILE = Path(tempfile.gettempdir()) / "sampling_workshop_watch_state.json"

QUERY = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef {
      target {
        ... on Commit {
          oid
          committedDate
          messageHeadline
        }
      }
    }
    issues(states: OPEN, first: 50, orderBy: {field: UPDATED_AT, direction: DESC}) {
      nodes {
        id
        number
        title
        body
        author { login }
        createdAt
        updatedAt
        lastEditedAt
        comments(last: 20) {
          totalCount
          nodes {
            id
            author { login }
            createdAt
            updatedAt
            body
          }
        }
        reactions(first: 50) {
          nodes {
            content
            createdAt
            user { login }
          }
        }
      }
    }
    pullRequests(states: OPEN, first: 50, orderBy: {field: UPDATED_AT, direction: DESC}) {
      nodes {
        id
        number
        title
        body
        author { login }
        createdAt
        updatedAt
        lastEditedAt
        headRefName
        headRefOid
        mergeable
        commits(last: 1) {
          totalCount
          nodes {
            commit {
              oid
              committedDate
              messageHeadline
            }
          }
        }
        comments(last: 20) {
          totalCount
          nodes {
            id
            author { login }
            createdAt
            updatedAt
            body
          }
        }
        reviews(last: 20) {
          totalCount
          nodes {
            id
            author { login }
            state
            submittedAt
            body
          }
        }
        reactions(first: 50) {
          nodes {
            content
            createdAt
            user { login }
          }
        }
      }
    }
  }
}
"""


def login_of(node):
    if not node:
        return "ghost"
    return node.get("login") or "ghost"


def fetch_state(owner, name):
    proc = subprocess.run(
        [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={QUERY}",
            "-f",
            f"owner={owner}",
            "-f",
            f"name={name}",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"GraphQL query failed (exit {proc.returncode}):\n{proc.stderr}\n")
        sys.exit(proc.returncode)
    data = json.loads(proc.stdout)
    if "errors" in data:
        sys.stderr.write(f"GraphQL errors:\n{json.dumps(data['errors'], indent=2)}\n")
        sys.exit(1)
    return data


def format_reactions(reactions):
    grouped = {}
    for r in (reactions or {}).get("nodes") or []:
        if not r or not r.get("content"):
            continue
        grouped.setdefault(r["content"], []).append(login_of(r.get("user")))
    return ", ".join(f"{k}:{len(v)}({','.join(v)})" for k, v in sorted(grouped.items()))


def summarize(data):
    repo = data["data"]["repository"]
    main_commit = repo["defaultBranchRef"]["target"]
    lines = [
        f"main: {main_commit['oid'][:7]} ({main_commit['committedDate']}) {main_commit['messageHeadline']}"
    ]

    lines.append("\n=== OPEN ISSUES ===")
    for iss in (repo["issues"].get("nodes") or []):
        if not iss:
            continue
        rx_str = format_reactions(iss.get("reactions"))
        lines.append(
            f"#{iss['number']} [{login_of(iss.get('author'))}] {iss['title']} "
            f"(created={iss['createdAt']}, edited={iss['lastEditedAt']}, "
            f"comments={iss['comments']['totalCount']}, rx=[{rx_str}])"
        )
        comments = [c for c in (iss["comments"].get("nodes") or []) if c]
        for c in comments[-3:]:
            preview = (c.get("body") or "").replace("\n", " ")[:140]
            lines.append(f"   - {login_of(c.get('author'))} ({c['createdAt']}): {preview}")

    lines.append("\n=== OPEN PULL REQUESTS ===")
    for pr in (repo["pullRequests"].get("nodes") or []):
        if not pr:
            continue
        rx_str = format_reactions(pr.get("reactions"))
        commits = [c for c in (pr["commits"].get("nodes") or []) if c and c.get("commit")]
        last_c = commits[-1]["commit"] if commits else {}
        lines.append(
            f"PR #{pr['number']} [{login_of(pr.get('author'))}] {pr['title']} "
            f"(head={pr['headRefOid'][:7]} {last_c.get('committedDate', '')}, "
            f"edited={pr['lastEditedAt']}, comments={pr['comments']['totalCount']}, rx=[{rx_str}])"
        )
        comments = [c for c in (pr["comments"].get("nodes") or []) if c]
        for c in comments[-3:]:
            preview = (c.get("body") or "").replace("\n", " ")[:140]
            lines.append(f"   - {login_of(c.get('author'))} ({c['createdAt']}): {preview}")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Poll a GitHub repository via GraphQL until open issues/PRs change."
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Loop until state changes compared to --state-file, then exit.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=10.0,
        help="Polling interval in seconds (default: 10).",
    )
    parser.add_argument(
        "--repo",
        default=f"{DEFAULT_OWNER}/{DEFAULT_NAME}",
        help=f"Target repository as owner/name (default: {DEFAULT_OWNER}/{DEFAULT_NAME}).",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help=f"Path to store last seen JSON state (default: {DEFAULT_STATE_FILE}).",
    )
    return parser.parse_args()


def watch_until_change(fetch_fn, state_file, interval, sleep_fn=time.sleep):
    """Poll fetch_fn until the serialized state differs from baseline.

    If state_file does not exist yet, the first snapshot is saved as the
    in-memory and on-disk baseline and polling continues until a later
    snapshot differs.
    """
    baseline = state_file.read_text() if state_file.exists() else None
    while True:
        state = fetch_fn()
        serialized = json.dumps(state, sort_keys=True, indent=2)
        if baseline is None:
            baseline = serialized
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_text(serialized)
            sleep_fn(interval)
            continue
        if serialized != baseline:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_text(serialized)
            return state
        sleep_fn(interval)


def main():
    args = parse_args()
    if "/" not in args.repo:
        sys.stderr.write("Error: --repo must be in owner/name format.\n")
        sys.exit(2)
    owner, name = args.repo.split("/", 1)

    if not args.watch:
        state = fetch_state(owner, name)
        args.state_file.parent.mkdir(parents=True, exist_ok=True)
        args.state_file.write_text(json.dumps(state, sort_keys=True, indent=2))
        print(summarize(state))
        return

    state = watch_until_change(
        lambda: fetch_state(owner, name),
        args.state_file,
        args.interval,
    )
    print("Change detected!")
    print(summarize(state))


if __name__ == "__main__":
    main()
