import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans'})
INK='#1f2933'; MUTED='#4a5561'
PH={'prep':('#e8eef7','#3b6ea8'),'fit':('#eaf4ec','#3f8a54'),'test':('#fbefe4','#b0652a')}
FS=7.0; U=3.3   # title font, line height in data units
cols=[
 ('prep','Data preparation',[
  ('Dataset','leaky columns dropped;\nfeatures X, target f_max'),
  ('(1) Train/test split 75/25','train_test_split(random_state = seed),\nbefore any other step'),
  ('(2) MCAR mask of f_max','rate p \u2208 {10, 30, 50, 70} %, drawn\nseparately in train and in test'),
  ('(3) Validation set V','20 % of the OBSERVED train rows\n(true f_max known)')]),
 ('fit','Learning (train set only)',[
  ('(4) Fit outside V','on observed train rows not in V:\nStandardScaler \u2192 GA-FS (Ridge proxy)\n\u2192 regressor = imputer; impute V: x\u0302_V'),
  ('(5) K quantile groups','score s_V \u2192 edges = quantiles of s_V\n\u2192 group g_V of each row of V'),
  ('(6) Calibration on V','GA: \u03b8* = (T_k, I_k, F_k), k = 1..K\nfitness: NRMSE + \u03bb|PICP \u2212 0.9| + \u03b7R\nscalar c_k; conformal q, q_k'),
  ('(7) Freeze','\u03b8*, c_k, q, q_k, edges, scaler,\nselected features, imputer')]),
 ('test','Frozen evaluation (test set)',[
  ('(8) Masked test rows only','impute x\u0302 \u2192 group with frozen edges'),
  ('Four outputs per row','regression x\u0302;  scalar c_k x\u0302\nneutro [c \u2212 h, c + h]\nconformal x\u0302 \u00b1 q  and  x\u0302 \u00b1 q_k|x\u0302|'),
  ('(9) Metrics vs. true f_max','points: RMSE, MAE, R\u00b2\nintervals: PICP, MPIW, Winkler\n(true test values used only here)')]),
]
W,GAP,X0,TOP=52,9,0,100
fig,ax=plt.subplots(figsize=(7.4,4.4)); ax.axis('off')
pos=[]
for ci,(ph,head,items) in enumerate(cols):
    f,e=PH[ph]; x=X0+ci*(W+GAP); y=TOP
    ax.text(x+W/2,TOP+4,head,ha='center',va='bottom',fontsize=7.8,fontweight='bold',color=e)
    ax.plot([x,x+W],[TOP+2.5]*2,color=e,lw=1.6)
    colpos=[]
    for t,d in items:
        h=5.2+U*(d.count('\n')+1); y0=y-h
        ax.add_patch(FancyBboxPatch((x,y0),W,h,boxstyle='round,pad=0,rounding_size=1.2',fc=f,ec=e,lw=1.0))
        ax.text(x+W/2,y-1.4,t,ha='center',va='top',fontsize=FS,fontweight='bold',color=INK)
        ax.text(x+W/2,y-4.6,d,ha='center',va='top',fontsize=FS-1.1,color=MUTED,linespacing=1.3)
        colpos.append((x,y0,y)); y=y0-4.5
    pos.append(colpos)
def arr(a,b,conn='arc3'):
    ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',color=INK,lw=0.9,shrinkA=0,shrinkB=0,mutation_scale=8,connectionstyle=conn))
for colpos in pos:
    for (x,y0,_),(_,_,y1) in zip(colpos,colpos[1:]): arr((x+W/2,y0),(x+W/2,y1))
# column jumps: bottom of col -> top of next, routed through the gutter
for ci in range(2):
    x,y0,_=pos[ci][-1]; nx,_,ny=pos[ci+1][0]
    gx=x+W+GAP/2
    ax.plot([x+W/2,x+W/2,gx,gx],[y0,y0-3,y0-3,ny-4],color=INK,lw=0.9)
    arr((gx,ny-4),(nx,ny-4))
ymin=min(p[1] for c in pos for p in c)
ax.text((3*W+2*GAP)/2,ymin-7,'Repeated for each dataset \u00d7 missing rate \u00d7 regressor \u00d7 seed (42\u201346).  The test set is first used in step (8).',
        ha='center',va='top',fontsize=6.6,style='italic',color=MUTED,wrap=True)
ax.set_xlim(-1,3*W+2*GAP+1); ax.set_ylim(ymin-11,TOP+9); ax.set_aspect('equal')
fig.savefig('results/multi_dataset/figs/fig3_pipeline.png',dpi=300,bbox_inches='tight',pad_inches=0.04,facecolor='white')
