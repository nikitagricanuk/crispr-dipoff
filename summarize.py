import json,copy
from pathlib import Path
root=Path(__file__).resolve().parent
compact=json.loads((root/'pilot_results/summary.json').read_text())
full=json.loads((root/'full_width_results/summary.json').read_text())
items=[]
for stage,study in [('compact',compact),('full_width_selection',full)]:
 for c in study['comparisons']:
  r=copy.deepcopy(c);r['stage']=stage;items.append(r)
order=sorted(range(len(items)),key=lambda i:items[i]['p_two_sided'])
previous=0.
for rank,idx in enumerate(order):
 previous=max(previous,min(1.,(len(items)-rank)*items[idx]['p_two_sided']))
 items[idx]['p_holm_global']=previous
 items[idx]['global_guide_test_significant_improvement']=previous<.05 and items[idx]['delta']>0
result={'comparisons':items,'family_size':len(items),'compact':compact,'full_width':full,
 'note':'Global Holm correction across the six compact comparisons and one full-width selection comparison. All evidence remains exploratory and conditional on the reused dataset and folds.'}

# Descriptive seed ensembles, computed after the planned tests. No new p-values.
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
ensemble_rows=[]
for variant in compact['variants']:
    frames=[]
    for seed in compact['config']['seeds']:
        frames.append(pd.concat([pd.read_csv(root / 'pilot_results' / f'{variant}_seed{seed}_fold{fold}.csv')
                                 for fold in range(5)]).sort_values('row'))
    p=np.mean([d.probability.values for d in frames],axis=0)
    y=frames[0].label.values
    precision,recall,_=precision_recall_curve(y,p)
    ensemble_rows.append(dict(variant=variant,seed_ensemble_pooled_ap=float(average_precision_score(y,p)),
        seed_ensemble_pr_auc=float(auc(recall,precision)),
        note='Post-hoc descriptive three-seed average; not comparable to the archived three-fold ensemble on different test guides.'))
pd.DataFrame(ensemble_rows).to_csv(root/'pilot_results/descriptive_seed_ensembles.csv',index=False)
result['descriptive_seed_ensembles']=ensemble_rows

overview_path = root / 'results-overview.json' if (root / 'results-overview.json').exists() else root.parent / 'results-overview.json'
overview_path.write_text(json.dumps(result,indent=2))
for c in items:
 print(c['stage'],c['variant'],c['metric'],'delta',round(c['delta'],4),'global Holm p',round(c['p_holm_global'],5),'block p',c['p_fold_block_sensitivity'])

if (root / 'bundle_results/summary.json').exists():
    from bundle_analysis import combine_existing
    combine_existing(root)
