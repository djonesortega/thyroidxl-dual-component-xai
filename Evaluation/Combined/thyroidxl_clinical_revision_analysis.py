"""Descriptive annotation audit and TI-RADS subgroup analysis; no model fitting."""
from pathlib import Path
import json
from collections import Counter
import pandas as pd
from scipy.stats import norm
import numpy as np
import argparse
parser=argparse.ArgumentParser(); parser.add_argument('--data',type=Path,default=Path(__file__).parent); parser.add_argument('--out',type=Path,default=Path(__file__).parent); a=parser.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
tr=json.loads((a.data/'train_annotations.json').read_text()); te=json.loads((a.data/'test_annotations.json').read_text()); p=pd.read_csv(a.data/'aligned_patient_predictions_4models.csv'); im=pd.read_csv(a.data/'aligned_image_predictions_4models.csv')
assert len(tr['info'])==3354 and len(te['info'])==739 and len(tr['images'])==9541 and len(te['images'])==2094
assert not set(tr['info'])&set(te['info'])
assert set(im.filename)=={v['file_name'] for v in te['images']}
assert p.patient_id.is_unique and set(p.patient_id)=={int(k) for k in te['info']}
labels={v['image_id']:v['category_id'] for v in te['annotations']}; ann=pd.DataFrame([(v['file_name'],v['patient_id'],labels[v['id']]) for v in te['images']],columns=['filename','patient_id','label']); assert ann.sort_values('filename').reset_index(drop=True).equals(im[['filename','patient_id','label']].sort_values('filename').reset_index(drop=True)); assert ann.groupby('patient_id').label.nunique().max()==1; assert np.array_equal(ann.groupby('patient_id').label.first().reindex(p.patient_id),p.label)
p['discordant']=(p.ConvNeXtTiny__score>=0.24900402128696442)!=(p.YOLOv8sSeg__score>0); assert p.discordant.sum()==77
assert sum(bool(v.get('nodule_2')) for v in te['info'].values())==0
meta=pd.DataFrame([{'patient_id':int(k),'tirads':v['nodule_1']['TIRADS'],'width':v['nodule_1']['Width'],'height':v['nodule_1']['Height']} for k,v in te['info'].items()]); p=p.merge(meta,on='patient_id',validate='one_to_one'); assert p.tirads.notna().all()
rows=[]
for k,g in p.groupby('tirads'):
 n=len(g); c=int(g.discordant.sum()); r=c/n; z=norm.ppf(.975); den=1+z*z/n; mid=(r+z*z/(2*n))/den; half=z*np.sqrt(r*(1-r)/n+z*z/(4*n*n))/den; rows.append(dict(tirads=k,patients=n,discordant=c,concordant=n-c,discordance_percent=100*r,wilson_low_percent=max(0,100*(mid-half)),wilson_high_percent=min(100,100*(mid+half))))
pd.DataFrame(rows).to_csv(a.out/'thyroidxl_tirads_discordance.csv',index=False)
dims=Counter((v['width'],v['height']) for v in tr['images']+te['images']); summary={'image_count':sum(dims.values()),'distinct_resolutions':len(dims),'most_common_resolution':dims.most_common(1)[0],'width_range':[min(w for w,h in dims),max(w for w,h in dims)],'height_range':[min(h for w,h in dims),max(h for w,h in dims)],'unpopulated_image_fields':{k:sum(bool(v.get(k)) for v in te['images']) for k in ['slice','position','parts','phonological','nuclear_morphology','nuclear_border','calcification']},'width_height_larger_value_quantiles_in_unverified_annotation_units':{str(k):g[['width','height']].max(axis=1).quantile([.25,.5,.75]).tolist() for k,g in p.groupby('discordant')}}
(a.out/'thyroidxl_annotation_audit.json').write_text(json.dumps(summary,indent=2)); print(pd.DataFrame(rows).to_string(index=False)); print(summary)
