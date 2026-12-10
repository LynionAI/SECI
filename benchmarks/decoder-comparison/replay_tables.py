"""Join graph and social results without pooling calibration or scoring protocols."""
import argparse
import csv
from pathlib import Path

ORDER=('prior','logistic','mlp','tcn','transformer','neuro','published')
NAMES={'prior':'Empirical prior','logistic':'Logistic regression','mlp':'MLP','tcn':'TCN','transformer':'Transformer',
       'neuro':'NeuroSECI (controlled refit)','published':'NeuroSECI (published checkpoint)'}

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(data, out):
    out.mkdir(exist_ok=True, parents=True)
    graph={(r['family'],r['modality'],r['metric']):r for r in read(data/'graph-summary.csv')}
    social={(r['model'],r['modality'],r['task'],r['cohort'],r['reference'],r['relation']):r for r in read(data/'social/social-summary.csv')}
    table=[]; modality=[]
    for family in ORDER:
        stats=family if family!='published' else 'NeuroSECI'
        smod=next(k[1] for k in social if k[0]=='prior') if family=='prior' else 'fusion'
        gm='all' if family=='prior' else 'fusion'
        g=lambda name: graph[family,gm,name]
        def subset(mode,task,cohort,ref,rel):
            return social[stats,mode,task,cohort,ref,rel]
        direct=subset(smod,'direction_accuracy','machine497','machine','all')
        human=subset(smod,'direction_accuracy','r4','human','all')
        gaze=subset(smod,'dyad_f1','r3','human','attention')
        assert int(direct['clips'])==497 and int(human['clips'])==27 and int(gaze['clips'])==37
        row={'system':NAMES[family]}
        for mode in ('eeg','fmri','fusion'):
            r=graph[family,'all' if family=='prior' else mode,'relation_macro']
            row['relation_macro_f1_'+mode]=r['matched_mean']
            row['relation_macro_f1_'+mode+'_sd']=r['matched_sd']
        for metric in ('presence_f1','temporal_iou','speech_f1','affect_macro','relation_micro','attention_f1'):
            row[metric+'_fusion']=g(metric)['matched_mean']
        table.append(row)
        for mode in (('prior',) if family=='prior' else ('eeg','fmri','fusion')):
            mode_s=smod if family=='prior' else mode;mode_g=gm if family=='prior' else mode
            row={'system':NAMES[family],'modality':mode}
            for metric,readout,cohort,ref,rel in [('direction497','direction_accuracy','machine497','machine','all'),
                                                 ('human_direction27','direction_accuracy','r4','human','all'),
                                                 ('human_attention37','dyad_f1','r3','human','attention')]:
                h=subset(mode_s,readout,cohort,ref,rel)
                for field in ('matched','exchanged','delta','matched_seed_sd','paired_ci_low','paired_ci_high','choice_change_rate'):
                    row[metric+'_'+field]=h[field]
            for metric in ('temporal_iou','affect_macro','relation_macro','relation_micro','attention_f1'):
                for key in ('matched_mean','matched_sd','exchanged_mean','delta_mean'):
                    row[metric+'_'+key]=graph[family,mode_g,metric][key]
            modality.append(row)
    write(out/'benchmark-main.csv',table);write(out/'benchmark-by-modality.csv',modality)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True, help='HF benchmarks/decoder-comparison/')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    main(args.results, args.out)
