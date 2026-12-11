import csv
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

out=Path('results/tcav_layer3_pilot')
with (out/'split.csv').open() as f: rows=list(csv.DictReader(f))
torch.set_num_threads(2)
font=ImageFont.load_default(size=16)
for method in ('bilateral','frequency'):
    groups={}
    for split in ('train','heldout'):
        data=[]
        for row in rows:
            if row['split']!=split:continue
            with np.load(out/'activations'/f'{row["sample_id"]}.npz') as z:
                data.append([z['original'],z[f'{method}_strong']])
        groups[split]=np.asarray(data)
    xtrain=np.concatenate([groups['train'][:,0],groups['train'][:,1]])
    center=xtrain.mean(0);scale=np.maximum(xtrain.std(0),1e-4)
    def tensors(x):
        n=len(x);return torch.tensor((np.concatenate([x[:,0],x[:,1]])-center)/scale,dtype=torch.float32),torch.cat((torch.zeros(n),torch.ones(n)))
    xt,yt=tensors(groups['train']);xv,yv=tensors(groups['heldout'])
    w=torch.nn.Parameter(torch.zeros(xt.shape[1]));b=torch.nn.Parameter(torch.zeros(()))
    opt=torch.optim.Adam([w,b],lr=.01)
    history=[]
    for e in range(801):
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(xt@w+b,yt);reg=loss+.005*w.square().sum()
        if e%10==0:
            with torch.no_grad():valid=F.binary_cross_entropy_with_logits(xv@w+b,yv).item()
            history.append((e,loss.item(),valid,reg.item()))
        if e<800:reg.backward();opt.step()
    with (out/f'{method}_loss_train_heldout.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(('epoch','train_bce','heldout_bce','train_objective_with_l2'));wr.writerows(history)
    canvas=Image.new('RGB',(900,560),'white');d=ImageDraw.Draw(canvas)
    d.text((30,15),f'{method}: train and held-out cross-entropy',fill='black',font=ImageFont.load_default(size=21))
    left,top,right,bottom=75,65,870,490
    ymax=max(max(row[1],row[2]) for row in history)*1.05
    d.line((left,top,left,bottom,right,bottom),fill='black',width=2)
    for i in range(6):
        y=bottom-(bottom-top)*i/5;d.line((left,y,right,y),fill='#dddddd');d.text((8,y-8),f'{ymax*i/5:.2f}',fill='black',font=font)
    for i in range(5):
        x=left+(right-left)*i/4;d.text((x-12,bottom+8),str(i*200),fill='black',font=font)
    for index,color in [(1,'#1768b2'),(2,'#d55828')]:
        d.line([(left+(right-left)*r[0]/800,bottom-(bottom-top)*r[index]/ymax) for r in history],fill=color,width=3)
    d.text((75,520),'epoch',fill='black',font=font);d.text((500,520),'train',fill='#1768b2',font=font);d.text((650,520),'held out',fill='#d55828',font=font)
    canvas.save(out/f'{method}_loss_train_heldout.png')
    model=np.load(out/f'{method}_cav.npz')
    diff=np.max(np.abs(model['lr_weights'] - w.detach().numpy()/scale))
    assert diff < 1e-5, diff
    print(method, 'final train and heldout BCE', history[-1][1:3], 'reproduced weights', diff)

summary=json.loads((out/'summary.json').read_text())
canvas=Image.new('RGB',(900,580),'white');d=ImageDraw.Draw(canvas)
d.text((30,15),'Held-out pairs: fraction increasing along each CAV',fill='black',font=ImageFont.load_default(size=21))
left,top,right,bottom=85,70,870,475
d.line((left,top,left,bottom,right,bottom),fill='black',width=2)
for i in range(6):
    y=bottom-(bottom-top)*i/5
    d.line((left,y,right,y),fill='#dddddd')
    d.text((20,y-8),f'{i*20}%',fill='black',font=font)
for i,name in enumerate(('light','medium','strong')):
    x=left+135+i*235
    d.text((x-30,bottom+12),name,fill='black',font=font)
    for j,(method,color) in enumerate((('bilateral','#1768b2'),('frequency','#d55828'))):
        v=summary['methods'][method]['heldout_positive_fractions'][name]
        y=bottom-(bottom-top)*v
        x0=x-54+j*60
        d.rectangle((x0,y,x0+45,bottom),fill=color)
        d.text((x0,y-23),f'{100*v:.0f}%',fill='black',font=font)
d.text((220,540),'bilateral',fill='#1768b2',font=font)
d.text((430,540),'frequency',fill='#d55828',font=font)
canvas.save(out/'heldout_projection_fractions.png')

canvas=Image.new('RGB',(900,460),'white');d=ImageDraw.Draw(canvas)
d.text((30,15),'Bootstrap CAV cosine similarity to full training CAV',fill='black',font=ImageFont.load_default(size=21))
left,right=150,840
for index,(method,color) in enumerate((('bilateral','#1768b2'),('frequency','#d55828'))):
    y=150+index*150
    d.text((20,y-12),method,fill='black',font=font)
    d.line((left,y,right,y),fill='#999999',width=2)
    for i in range(6):
        x=left+(right-left)*i/5
        d.line((x,y-6,x,y+6),fill='#999999')
        if index==1:d.text((x-8,y+25),f'{i/5:.1f}',fill='black',font=font)
    for j,value in enumerate(summary['methods'][method]['bootstrap_cav_cosines']):
        x=left+(right-left)*value
        y_offset=(j%3-1)*12
        d.ellipse((x-5,y+y_offset-5,x+5,y+y_offset+5),fill=color)
d.text((290,420),'12 bootstrap resamples per method',fill='black',font=font)
canvas.save(out/'bootstrap_cav_cosines.png')
