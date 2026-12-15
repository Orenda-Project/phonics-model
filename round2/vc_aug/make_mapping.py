"""Write mapping.tsv: speaker id (47) <-> Sound Out id, source status, weak flag. Usage: make_mapping.py sources.jsonl"""
import json, sys
from ids import *
src = [json.loads(l) for l in open(sys.argv[1])]
so = {r['so_id']: r for r in src if r['origin'] == 'sound_out'}; web = {r['spk_id'] for r in src if r['origin'] == 'web_ref'}
rows = ['speaker_id\tsound_out_id\tclass\tweak_r9b\tapproved_sound_out_source\tweb_reference_source\tnote']
for s, o in SPK2SO.items():
    has = bool(o and o in so); note = ''
    if o in SO_EXCLUDED: note = f'Sound Out id {o} has no ear-correct take (RECORDING-REQUEST 2026-12-15)'
    elif o is None: note = 'no Sound Out sound with this identity'
    elif o == 'ao': note = ''
    rows.append(f"{s}\t{o or '-'}\t{CLASS[s]}\t{'yes' if s in WEAK_SPK else 'no'}\t{'yes' if has else 'NO'}\t{'yes' if s in web else 'no'}\t{note}")
rows.append("-\tng-k\tsonorant+stop\tno\tyes\tno\tSound Out only ('nk' as in bank): no speaker id")
open('mapping.tsv', 'w').write('\n'.join(rows) + '\n')
print('\n'.join(rows)); print('speaker ids with no approved Sound Out source:', [s for s, o in SPK2SO.items() if not (o and o in so)])
