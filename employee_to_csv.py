import csv
import re

from build_dataset import _normalize

SRC = 'data/enron-employees.txt'
DST = 'data/enron-employees.csv'

# Fields are separated by a tab or a run of 2+ spaces; names themselves contain single spaces
SEP = re.compile(r"\t+|\s{2,}")
MISSING = {'xxx', 'N/A'}

rows = []
with open(SRC, encoding='utf-8', errors='ignore') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        login, *fields = SEP.split(line)
        fields = ['' if x.strip() in MISSING else x.strip() for x in fields]
        name = fields[0] if len(fields) > 0 else ''
        title = fields[1] if len(fields) > 1 else ''
        # Anything past the title is a department/role description; keep it as one field
        dept = ' '.join(x for x in fields[2:] if x)

        email = _normalize(f"{login}@enron.com")
        if email is None:
            print(f"Couldn't normalize {login!r}, skipping")
            continue
        rows.append((email, name, title, dept))

with open(DST, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['email', 'name', 'title', 'department'])
    w.writerows(rows)

print(f"Wrote {len(rows)} employees to {DST}")