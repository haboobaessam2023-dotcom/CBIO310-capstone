#!/usr/bin/env python
# coding: utf-8

# # CBIO310 Capstone: Nuclear morphology of benign and malignant breast masses
# **Track D (cancer and tumor biology: cell morphology)**
# 
# **Research questions**
# 1. RQ1: Which nuclear features differ most between malignant and benign samples, and by how much? (H1: malignant nuclei are larger and more irregular.)
# 2. RQ2: How redundant are the measurements? (H2: radius, perimeter and area carry nearly the same information.)
# 3. RQ3: Does unsupervised PCA separate the two diagnoses? (H3: yes, mainly along the first component.)
# 4. RQ4: Is within-sample variability (standard error of size) greater in malignant samples? (H4: yes.)
# 
# **AI use:** code and text were drafted with an AI assistant (Claude, Anthropic).

# ## 1. Data
# Wisconsin Diagnostic Breast Cancer (UCI, DOI 10.24432/C5DW2B), as distributed with scikit-learn. One row per patient sample (fine-needle aspirate image). Ten nuclear features, each summarised as mean, standard error (`se`) and `worst` (mean of the three largest values).

# In[1]:


from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.datasets import load_breast_cancer
sns.set_theme(style='whitegrid'); Path('figures').mkdir(exist_ok=True); Path('data').mkdir(exist_ok=True)
raw=load_breast_cancer(as_frame=True)
df=raw.frame.copy()
def rename(n):
    n=n.replace(' ','_')
    if n.startswith('mean_'): return n[5:]+'_mean'
    if n.startswith('worst_'): return n[6:]+'_worst'
    return n[:-6]+'_se'
df.columns=[rename(c) if c!='target' else c for c in df.columns]
df['diagnosis']=df.pop('target').map({0:'Malignant',1:'Benign'})
df.to_csv('data/wdbc.csv',index=False)
features=[c for c in df.columns if c!='diagnosis']
print(df.shape); print(df.diagnosis.value_counts())


# ## 2. Data quality

# In[2]:


print('Missing:',int(df.isna().sum().sum()),'| Duplicate rows:',int(df.duplicated().sum()))
print(df.dtypes.value_counts())
print('Negative values:',int((df[features]<0).sum().sum()))
bases=[c[:-5] for c in features if c.endswith('_mean')]
print('worst < mean violations:',sum(int((df[b+'_worst']<df[b+'_mean']).sum()) for b in bases))
zero=(df.concavity_mean==0)
print('Samples with zero concavity:',int(zero.sum()), df.loc[zero,'diagnosis'].value_counts().to_dict())
q1,q3=df[features].quantile(.25),df[features].quantile(.75)
out=(df[features]<q1-1.5*(q3-q1))|(df[features]>q3+1.5*(q3-q1))
print('Samples with at least one IQR outlier:',int(out.any(axis=1).sum()))
print(out.groupby(df.diagnosis).mean().mean(axis=1).round(3))
skew=df[features].skew(); logged=np.log1p(df[features]).skew()
print('Features with |skew|>1: raw',int((skew.abs()>1).sum()),'| log1p',int((logged.abs()>1).sum()))


# **Decisions.** No rows removed: there are no missing or duplicate records, and extreme values are plausible biology (large irregular nuclei). Zeros in concavity are kept as "no concave region detected". Group tests are rank-based, so they need no transformation. PCA uses `log1p` then z-scores to reduce skew and put features on one scale. For small-valued features `log1p` changes little.

# ## 3. Statistics (RQ1)
# Mann-Whitney U (two-sided), Benjamini-Hochberg correction over all 30 features, Cliff's delta (positive = higher in malignant), and bootstrap 95% CI for the median difference.

# In[3]:


rng=np.random.default_rng(42); M_,B_=df[df.diagnosis=='Malignant'],df[df.diagnosis=='Benign']
rows=[]
for f in features:
    m,b=M_[f].to_numpy(),B_[f].to_numpy()
    U,p=stats.mannwhitneyu(m,b,alternative='two-sided')
    boot=np.median(rng.choice(m,(5000,len(m))),axis=1)-np.median(rng.choice(b,(5000,len(b))),axis=1)
    lo,hi=np.percentile(boot,[2.5,97.5])
    rows.append((f,np.median(m),np.median(b),np.median(m)-np.median(b),lo,hi,2*U/(len(m)*len(b))-1,p))
res=pd.DataFrame(rows,columns=['feature','median_M','median_B','diff','ci_low','ci_high','cliffs_delta','p'])
res['q_BH']=stats.false_discovery_control(res.p)
res=res.sort_values('cliffs_delta',ascending=False).reset_index(drop=True)
res.to_csv('data/group_comparison.csv',index=False)
print('Significant (q<0.05):',int((res.q_BH<.05).sum()),'of',len(res))
print(res.round(4).to_string())


# ## 4. Figures

# In[4]:


pal={'Benign':'#2a7fb8','Malignant':'#d1495b'}


# In[5]:


ax=df.diagnosis.value_counts().plot.bar(color=['#2a7fb8','#d1495b'],figsize=(5,3.5),rot=0)
ax.bar_label(ax.containers[0]); ax.set(title='Samples per diagnosis',xlabel='Diagnosis',ylabel='Number of samples')
plt.tight_layout(); plt.savefig('figures/fig1.png',dpi=200,bbox_inches='tight'); plt.show()


# **Figure 1.** Class balance: benign samples outnumber malignant ones.

# In[6]:


fig,axs=plt.subplots(2,2,figsize=(9,6.5))
for ax,(f,l) in zip(axs.flat,[('radius_mean','Mean radius (image units)'),('area_mean','Mean area (image units squared)'),('concave_points_mean','Mean concave points'),('texture_mean','Mean texture (grey-level SD)')]):
    sns.violinplot(data=df,x='diagnosis',y=f,hue='diagnosis',order=['Benign','Malignant'],palette=pal,cut=0,ax=ax,legend=False); ax.set(title=l,xlabel='',ylabel=l.split(' (')[0])
fig.suptitle('Nuclear features by diagnosis')
plt.tight_layout(); plt.savefig('figures/fig2.png',dpi=200,bbox_inches='tight'); plt.show()


# **Figure 2.** Distributions of four features. Malignant samples are shifted upward, with overlap.

# In[7]:


t=res.head(12).iloc[::-1]
plt.figure(figsize=(7,4.5)); plt.barh(t.feature,t.cliffs_delta,color='#d1495b'); plt.xlim(0,1)
plt.title("Largest effect sizes (malignant vs benign)"); plt.xlabel("Cliff's delta")
plt.tight_layout(); plt.savefig('figures/fig3.png',dpi=200,bbox_inches='tight'); plt.show()


# **Figure 3.** The twelve largest effects. Size and concavity features dominate.

# In[8]:


cols=[b+'_mean' for b in bases]
plt.figure(figsize=(8,6.5)); sns.heatmap(df[cols].corr('spearman'),annot=True,fmt='.2f',cmap='vlag',center=0,vmin=-1,vmax=1,annot_kws={'size':7})
plt.title('Spearman correlation of mean features')
plt.tight_layout(); plt.savefig('figures/fig4.png',dpi=200,bbox_inches='tight'); plt.show()


# **Figure 4.** Radius, perimeter and area are nearly interchangeable (RQ2).

# In[9]:


X=np.log1p(df[features]); Z=(X-X.mean())/X.std()
U,S,Vt=np.linalg.svd(Z,full_matrices=False); ev=S**2/(S**2).sum(); sc=U*S
if Vt[0].sum()<0: Vt[0]*=-1; sc[:,0]*=-1
print('Explained variance:',ev[:5].round(3),'cumulative 2:',ev[:2].sum().round(3))
print('PC1 AUC:',round(stats.mannwhitneyu(sc[df.diagnosis=='Malignant',0],sc[df.diagnosis=='Benign',0]).statistic/(len(M_)*len(B_)),3))
print(pd.Series(Vt[0],index=features).sort_values(ascending=False).head(6).round(3))


# In[10]:


plt.figure(figsize=(7,5)); sns.scatterplot(x=sc[:,0],y=sc[:,1],hue=df.diagnosis,palette=pal,s=18,alpha=.7)
plt.title('PCA of 30 standardised features'); plt.xlabel(f'PC1 ({ev[0]:.1%} of variance)'); plt.ylabel(f'PC2 ({ev[1]:.1%} of variance)')
plt.tight_layout(); plt.savefig('figures/fig5.png',dpi=200,bbox_inches='tight'); plt.show()


# **Figure 5.** Diagnosis was not used to compute the components, yet the groups separate mostly along PC1 (RQ3).

# In[11]:


plt.figure(figsize=(7,5)); sns.scatterplot(data=df,x='radius_mean',y='concave_points_mean',hue='diagnosis',palette=pal,s=18,alpha=.7)
plt.title('Size versus contour irregularity'); plt.xlabel('Mean radius (image units)'); plt.ylabel('Mean concave points')
plt.tight_layout(); plt.savefig('figures/fig6.png',dpi=200,bbox_inches='tight'); plt.show()


# **Figure 6.** Size and irregularity together separate the groups better than either alone, visually.

# In[12]:


fig,axs=plt.subplots(1,2,figsize=(9,3.8))
for ax,f,l in zip(axs,['radius_se','area_se'],['Radius standard error','Area standard error']):
    sns.boxplot(data=df,x='diagnosis',y=f,hue='diagnosis',order=['Benign','Malignant'],palette=pal,ax=ax,legend=False); ax.set_yscale('log'); ax.set(title=l,xlabel='',ylabel=l+' (log scale)')
plt.tight_layout(); plt.savefig('figures/fig7.png',dpi=200,bbox_inches='tight'); plt.show()


# **Figure 7.** Variability of nuclear size is higher in malignant samples (RQ4).

# ## 5. Sensitivity check and limitations
# Standard error grows with the mean, so RQ4 is re-checked using the ratio `se / mean`.

# In[13]:


for b in ['radius','area']:
    r=df[b+'_se']/df[b+'_mean']; m,bn=r[df.diagnosis=='Malignant'],r[df.diagnosis=='Benign']
    U,p=stats.mannwhitneyu(m,bn); print(b,'median M',round(m.median(),4),'B',round(bn.median(),4),'delta',round(2*U/(len(m)*len(bn))-1,3),'p',p)
print(df[['radius_mean','perimeter_mean','area_mean']].corr('spearman').round(4))


# ## 6. Conclusions
# See the scientific report. These are associations from one centre's image-derived measurements; they are not a diagnostic tool and do not show causation.
