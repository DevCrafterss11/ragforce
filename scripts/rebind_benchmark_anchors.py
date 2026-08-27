#!/usr/bin/env python3
"""Rebind reviewed benchmark anchors to document IDs in the active database."""
import argparse, json, sqlite3

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--database', required=True)
    p.add_argument('--benchmark', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    con = sqlite3.connect(a.database)
    con.row_factory = sqlite3.Row
    chunks = con.execute('''
      SELECT c.*, d.id AS document_id, d.title AS document_title
      FROM chunks c JOIN document_versions v ON c.version_id=v.id
      JOIN documents d ON v.document_id=d.id
      WHERE d.active_version_id=v.id
    ''').fetchall()
    data = json.load(open(a.benchmark, encoding='utf-8'))
    rebound = 0
    for item in data['items']:
        for anchor in item.get('anchors', []):
            matches = [c for c in chunks if c['document_title'] == anchor['document_title']
                       and (anchor.get('page') is None or c['page'] == anchor['page'])
                       and (not anchor.get('heading') or c['heading'] == anchor['heading'])
                       and anchor['contains'] in str(c['text'])]
            document_ids = {c['document_id'] for c in matches}
            if len(document_ids) != 1:
                raise SystemExit(f"anchor match count {len(matches)}: {anchor['document_title']} / {anchor['contains'][:60]}")
            anchor['document_id'] = next(iter(document_ids))
            rebound += 1
    provenance = data.get('provenance')
    data['provenance'] = {'original': provenance} if isinstance(provenance, str) else dict(provenance or {})
    data['provenance']['anchor_binding'] = 'rebound to active database document IDs'
    data['provenance']['database'] = a.database
    data['rebound_anchor_count'] = rebound
    with open(a.output, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(f'rebound={rebound} output={a.output}')

if __name__ == '__main__': main()
