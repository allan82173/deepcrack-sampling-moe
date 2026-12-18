"""Locked endpoint comparison for the promoted operating-point rule with shared controls.

Only the gate deciding which batch to replace differs from the BCE ranking policy.
Both alternatives retain the BCE-derived tile choice *within* each batch.
"""
import json
from evaluate_transfer import OUT, SEEDS, cost_match, evaluate, snapshot

CANDIDATE='operating_gate'
PATTERN='{seed}/{arm}-{epoch:02}.pt'


def cost_record(seed, arm, epoch):
    folder=OUT/str(seed)
    if arm=='random':
        return json.loads((folder/f'epoch-{epoch:02}.json').read_text())
    assert arm==CANDIDATE
    row=json.loads((folder/CANDIDATE/f'epoch-{epoch:02}.json').read_text())
    fit,selection,common=[float(row[k]) for k in ('fit_seconds','selection_seconds','common_seconds')]
    assert min(fit,selection,common)>=0
    # Gate has to score both candidate batches against both objective gradients.
    return dict(fit_seconds={arm: fit},selection_seconds={arm: selection},
                natural_selection_seconds={arm:selection},common_seconds=common)


def files(arms):
    return {s:{a:(60,OUT/PATTERN.format(seed=s,arm=a,epoch=60)) for a in arms} for s in SEEDS}


def main():
    arms=('random',CANDIDATE)
    assert (OUT/'operating.complete').is_file()
    matched, costs=cost_match(SEEDS,arms,PATTERN,cost_row=cost_record)
    snapshot(OUT/'cost-operating.json',costs)
    evaluate({'60':files(arms),'equal_downstream_time':matched},SEEDS,arms,suffix='-operating')
    contrast=('ranked',CANDIDATE)
    evaluate({'60':files(contrast)},SEEDS,contrast,suffix='-operating-vs-bce')


if __name__=='__main__':
    main()
