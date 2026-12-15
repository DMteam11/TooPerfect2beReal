import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('results/tcav_univfd')
out=root/'cav_analysis'
out.mkdir(exist_ok=True)
def read(name):
 with (root/name).open() as f:return list(csv.DictReader(f))
labels=['Skin','Background','Whole image']
colors=['#087e75','#b45b2a','#6552a3']
fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
for ti,token in enumerate(('patch','cls')):
 for ri,region in enumerate(('skin','background','global')):
  ax=axs[ti,ri]
  rows=[r for r in read('pilot_projections.csv') if r['block']=='11' and r['token']==token and r['region']==region]
  vals=np.array([[float(r[k]) for k in ('original','light','medium','strong')] for r in rows])
  vals-=vals[:,0,None]
  for x in vals:ax.plot(range(4),x,color=colors[ri],alpha=.07,lw=.7)
  ax.plot(range(4),np.median(vals,axis=0),color=colors[ri],lw=2.5,label='Median')
  ax.axhline(0,color='#8997a7',lw=.7)
  ax.set_xticks(range(4),['Original','Light','Medium','Strong'])
  ax.set_title(f'{token.upper()} · {labels[ri]}')
  ax.set_ylabel('CAV projection change')
  ax.spines[['top','right']].set_visible(False)
fig.suptitle('UnivFD CAV projection across smoothing levels · 109 held-out images',fontsize=15)
fig.savefig(out/'heldout_projections.png',dpi=160)
plt.close(fig)
with np.load(root/'pilot.npz') as p:vectors=p['vectors']
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ti,token in enumerate(('patch','cls')):
 ax=axs[ti]; values=[]
 for ri,region in enumerate(('skin','background','global')):
  with np.load(root/'controls'/f'{token}_{region}.npz') as c:
   values.append(c['bootstrap'] @ vectors[ti*3+ri])
 ax.boxplot(values,labels=labels,showfliers=True)
 for i,v in enumerate(values,1):
  jitter=np.random.default_rng(7+i).uniform(-.1,.1,len(v))
  ax.scatter(i+jitter,v,s=12,alpha=.5,color=colors[i-1])
 ax.set_title(token.upper());ax.set_ylabel('Cosine with full-data CAV');ax.set_ylim(0,1.03)
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
fig.suptitle('Pilot group-bootstrap CAV stability · 30 resamples',fontsize=15)
fig.savefig(out/'bootstrap_stability.png',dpi=160)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ti,token in enumerate(('patch','cls')):
 c=np.array([[vectors[ti*3+i]@vectors[ti*3+j] for j in range(3)] for i in range(3)])
 im=axs[ti].imshow(c,vmin=-1,vmax=1,cmap='RdBu_r')
 for i in range(3):
  for j in range(3):axs[ti].text(j,i,f'{c[i,j]:.2f}',ha='center',va='center',color='white' if abs(c[i,j])>.6 else 'black')
 axs[ti].set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,title=token.upper())
fig.colorbar(im,ax=axs,shrink=.8,label='Cosine similarity')
fig.suptitle('Similarity among full-data CAV directions',fontsize=15)
fig.savefig(out/'cav_cosines.png',dpi=160)
