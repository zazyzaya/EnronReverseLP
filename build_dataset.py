import os
import re
import email
import math
from collections import Counter
from datetime import datetime, timezone
from email.utils import getaddresses, parsedate_to_datetime

import torch
from joblib import Parallel, delayed
from torch_geometric.data import Data
from tqdm import tqdm

ROOT = '/raid1_12tb/datasets/EnronEmails/'

RECIPIENT_FIELDS = ("To", "Cc", "Bcc")
# Bcc is still parsed for the recipient set, but it's an exact copy of Cc in this
# corpus, so it gets no feature column
FEATURE_FIELDS = ("To", "Cc")

# Real span of the corpus; dates outside it (e.g. 1979, 2044) are corrupt headers
DATE_LO = int(datetime(1998, 11, 29, tzinfo=timezone.utc).timestamp())
DATE_HI = int(datetime(2002, 7, 1, tzinfo=timezone.utc).timestamp())
CHUNK_SIZE = 2048

# The CMU Enron release strips attachment bodies, but leaves "<<filename.ext>>" stubs in the text
ATTACHMENT_STUB = re.compile(r"<<[^<>\n]+\.\w{2,4}>>")

EDGE_FEAT_NAMES = [
    "is_to", "is_cc",
    "has_attachment", "is_reply", "is_forward",
    "log_n_recipients", "log_body_len",
]


LOCAL_PART = re.compile(r"[a-z0-9][a-z0-9._-]*")
DOMAIN = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")


def _normalize(addr):
    # Lotus Notes conversion left quote/dot debris in Enron addresses:
    # ".'wagman@", "kriendler'.'jason@", "e..olmstead@", "pherrington'@"
    local, _, domain = addr.lower().strip().strip("'\"").rpartition("@")
    local = re.sub(r"[\"'`]", "", local)
    local = re.sub(r"\.{2,}", ".", local).strip(".")
    if LOCAL_PART.fullmatch(local) and DOMAIN.fullmatch(domain):
        return f"{local}@{domain}"
    return None


def _addrs(msg, field):
    # strict=False: the strict default (patched 3.11+) returns nothing for the whole
    # header if any single address in it is malformed
    out = {_normalize(a) for _, a in getaddresses(msg.get_all(field, []), strict=False)}
    out.discard(None)
    return out


def _body_and_attachment(msg):
    body, has_att = [], False
    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_filename() or part.get_content_disposition() == "attachment":
            has_att = True
        elif part.get_content_type() == "text/plain":
            payload = part.get_payload()
            body.append(payload if isinstance(payload, str) else "")
    body = "\n".join(body)
    return body, has_att or bool(ATTACHMENT_STUB.search(body))


def _parse_files(filepaths):
    """Runs in a worker process. Returns plain-Python records for a chunk of emails."""
    records, skipped = [], Counter()
    for filepath in filepaths:
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                msg = email.message_from_file(f)
        except Exception as e:
            print(e)
            skipped["unreadable"] += 1
            continue

        senders = sorted(_addrs(msg, "From"))
        if not senders:
            skipped["no_sender"] += 1
            continue
        sender = senders[0]

        # Temporal graph: skip messages with no usable timestamp
        try:
            date = parsedate_to_datetime(msg.get("Date"))
            if date.tzinfo is None:
                # Otherwise .timestamp() would use this machine's local timezone
                date = date.replace(tzinfo=timezone.utc)
            timestamp = int(date.timestamp())
        except Exception:
            skipped["no_date"] += 1
            continue

        fields = {f: _addrs(msg, f) - {sender} for f in RECIPIENT_FIELDS}
        recipients = frozenset().union(*fields.values())
        if not recipients:
            skipped["no_recipients"] += 1
            continue

        subject = (msg.get("Subject") or "").strip()
        subj = subject.lower()
        body, has_att = _body_and_attachment(msg)
        shared = [
            float(has_att),
            float(subj.startswith("re:")),
            float(subj.startswith(("fw:", "fwd:"))),
            math.log1p(len(recipients)),
            math.log1p(len(body)),
        ]
        records.append((sender, timestamp, subject, recipients, fields, shared))
    return records, skipped


def _parse_chunk(i, filepaths):
    # Chunks finish out of order; return the index so node ids stay deterministic
    return (i, *_parse_files(filepaths))


def build_enron_graph(maildir_root, directed=True):
    # os.walk rather than glob("**/*"): glob also returns directories, and filtering
    # them out with os.path.isfile costs an extra stat() on each of the ~500k paths
    filepaths = sorted(
        os.path.join(root, f) for root, _, files in os.walk(maildir_root) for f in files
    )
    chunks = [filepaths[i:i + CHUNK_SIZE] for i in range(0, len(filepaths), CHUNK_SIZE)]
    # Results stream back as each chunk finishes, so the bar lives in the main
    # process only; nothing needs to be shared between workers
    jobs = Parallel(n_jobs=-1, return_as="generator_unordered")(
        delayed(_parse_chunk)(i, c) for i, c in enumerate(chunks)
    )
    per_chunk = [None] * len(chunks)
    skipped = Counter()
    for i, records, chunk_skipped in tqdm(jobs, total=len(chunks), desc="Parsing", unit="chunk"):
        per_chunk[i] = records
        skipped += chunk_skipped

    node_ids = {}
    src, dst, ts, feats = [], [], [], []
    seen = set()

    def nid(addr):
        if addr not in node_ids:
            node_ids[addr] = len(node_ids)
        return node_ids[addr]

    # Dedup must happen after the merge: the same email shows up in the sender's
    # sent folders and in every recipient's inbox, i.e. across different workers
    for records in per_chunk:
        for sender, timestamp, subject, recipients, fields, shared in records:
            key = (sender, timestamp, subject, recipients)
            if key in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(key)

            # Filtered here, before nid(), so out-of-range emails don't leave isolated nodes
            if not DATE_LO <= timestamp < DATE_HI:
                skipped["bad_date"] += 1
                continue

            if 'enron.com' not in sender: 
                skipped['external-email'] += 1
                continue 

            s = nid(sender)
            # sorted(): set order depends on per-process string hashing
            for r in sorted(recipients):
                if 'enron.com' not in r:
                    skipped['external-email'] += 1
                    continue 

                src.append(s)
                dst.append(nid(r))
                ts.append(timestamp)
                feats.append([float(r in fields[f]) for f in FEATURE_FIELDS] + shared)

    print(f"{len(filepaths)} files -> {len(seen) - skipped['bad_date']} emails, {len(src)} edges; skipped: {dict(skipped)}")

    # Name fragments ("wagman@"), reversed/garbled names ("bob.dave@") and mailing
    # lists ("enw.all@") only ever appear as recipients. Keep addresses that both
    # sent and received, i.e. ones that behave like real mailboxes
    active = set(src) & set(dst)
    old_names = list(node_ids)
    remap = {old: new for new, old in enumerate(sorted(active))}
    keep = [i for i in range(len(src)) if src[i] in active and dst[i] in active]
    print(f"Kept {len(remap)}/{len(old_names)} nodes that both send and receive, "
          f"{len(keep)}/{len(src)} edges")
    src = [remap[src[i]] for i in keep]
    dst = [remap[dst[i]] for i in keep]
    ts = [ts[i] for i in keep]
    feats = [feats[i] for i in keep]
    node_names = [old_names[old] for old in sorted(active)]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    t = torch.tensor(ts, dtype=torch.long)
    edge_attr = torch.tensor(feats, dtype=torch.float).reshape(-1, len(EDGE_FEAT_NAMES))

    if not directed:
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        t = torch.cat([t, t])
        edge_attr = torch.cat([edge_attr, edge_attr])

    # Chronological edge order, as temporal GNN loaders expect
    perm = t.argsort(stable=True)

    return Data(
        edge_index=edge_index[:, perm],
        edge_attr=edge_attr[perm],
        # Seconds since DATE_LO (a Sunday) rather than since the epoch (a Thursday),
        t=t[perm] - DATE_LO,
        t0=DATE_LO,
        num_nodes=len(node_names),
        node_names=node_names,
        edge_feat_names=EDGE_FEAT_NAMES,
    )

if __name__ == '__main__':
    g = build_enron_graph(ROOT)
    torch.save(g, 'data/enron_graph.pt')