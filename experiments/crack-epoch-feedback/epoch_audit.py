import json
from pathlib import Path
import numpy as np

def summarize(folder):
    folder=Path(folder)
    rec=json.loads((folder/'result.json').read_text())
    traces=[json.loads(l) for l in (folder/'trace.jsonl').read_text().splitlines()]
    probes=[a for t in traces for a in t['audits']]
    recall=[r['val']['thin_recall'] for r in traces if 'val' in r]+[rec['validation']['thin_recall']]
    drift=[(a['probe_after'][0]-a['probe_after'][1])-(a['probe_before'][0]-a['probe_before'][1]) for a in probes]
    return dict(endpoint=rec['validation']['thin_recall'],iou=rec['validation']['iou'],
                curve=float(np.mean(recall)),low=min(recall),high=max(recall),
                probe_gap_delta=float(np.mean(drift)),
                head_update=float(np.mean([a['relative_update']['decode_head.classifier.weight'] for a in probes])),
                encoder_update=float(np.mean([a['relative_update']['segformer.encoder.patch_embeddings.0.proj.weight'] for a in probes])),
                steps=rec['steps'],seconds=rec['branch_seconds'])

if __name__=='__main__':
    import sys
    for p in sys.argv[1:]:
        print(p,summarize(p))
