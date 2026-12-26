"""Diagnostic only, not for merge: make the FIFO journey test log what FOLLOWER_1 sent to the model.

Usage: python fifo_patch.py tests/gateway/test_journey_compress_restart_fifo.py
Writes, before the failing wire assertion, the model requests (model, first chars, wire size), each
follower's wire (role, first chars, size per message) and the compression lines of the daemon logs to
$DIAG_DIR/diag-fifo.log (or /tmp/diag-fifo.log).
"""
import sys
from pathlib import Path

path = Path(sys.argv[1])
src = path.read_text()
anchor = ("        for name in FOLLOWERS:\n"
          "            wire = next(r['wire'] for r in peer.requests if r['text'] == name)\n")
assert src.count(anchor) == 1, 'anchor not found exactly once'
probe = '''        import glob as _g, os as _os
        _out = open(_os.path.join(_os.environ.get('DIAG_DIR') or '/tmp', 'diag-fifo.log'), 'a')
        print('DIAG', restart, 'requests', [(r['model'], r['text'][:14], len(r['wire'])) for r in peer.requests], file=_out)
        for _n in FOLLOWERS:
            _w = next(r['wire'] for r in peer.requests if r['text'] == _n)
            print('DIAG', restart, _n, [(m.get('role'), str(m.get('content', ''))[:24], len(str(m.get('content', ''))))
                                        for m in json.loads(_w)], file=_out)
        for _f in sorted(_g.glob(str(home / '**' / '*.log'), recursive=True)):
            for _line in open(_f, errors='replace'):
                if any(k in _line for k in ('ompress', 'hreshold', 'reflight', 'context_length', 'ontext length')):
                    print('DIAG', restart, 'log', Path(_f).name, _line.rstrip()[:400], file=_out)
        _out.close()
'''
src = src.replace(anchor, probe + anchor)
variant = sys.argv[2] if len(sys.argv) > 2 else 'orig'
if variant == 't13800':  # threshold halfway between the PRESSURE_3 and PRESSURE_4 estimates
    assert src.count("'threshold_tokens': 12000") == 1
    src = src.replace("'threshold_tokens': 12000", "'threshold_tokens': 13800")
elif variant == 'pad650':  # smaller pressure replies: PRESSURE_3 clearly under 12000
    assert src.count("'historical detail ' * 700") == 1
    src = src.replace("'historical detail ' * 700", "'historical detail ' * 650")
else:
    assert variant == 'orig', variant
path.write_text(src)
print('DIAG patched', path, variant)
