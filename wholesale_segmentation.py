# %% [markdown]
# # Customer Segmentation for a Wholesale Distributor
# **Artificial Intelligence and Machine Learning Methods | Project 2**
#
# **Student:** Aysel Yusifova | **Group:** M666i5
#
# Individual submission: one student is listed. The assignment specifies two students, so confirm permission for solo submission. The draft analysis was prepared with AI assistance; reproduce and review the results before submission.
#
# **Dataset:** Cardoso, M. (2013), Wholesale customers, UCI Machine Learning Repository, DOI https://doi.org/10.24432/C5030X (CC BY 4.0).
#
# Business question: can unsupervised spending patterns identify useful customer segments for assortment, replenishment and retention? No target is used in clustering.
#
# **Run:** use Python 3.11+ with packages in requirements.txt, open this notebook in the repository root and run all cells. The original data is included; if absent, the official UCI ZIP is downloaded. All figures and numeric outputs are saved in results/.
# %%
from pathlib import Path
import io, json, zipfile, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score)
from threadpoolctl import threadpool_limits

SEED=42
DATA=Path('data/Wholesale customers data.csv')
OUT=Path('results'); OUT.mkdir(exist_ok=True)
if not DATA.exists():
    DATA.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen('https://archive.ics.uci.edu/static/public/292/wholesale+customers.zip') as r:
        with zipfile.ZipFile(io.BytesIO(r.read())) as z:
            DATA.write_bytes(z.read(DATA.name))
df=pd.read_csv(DATA)
FEATURES=['Fresh','Milk','Grocery','Frozen','Detergents_Paper','Delicassen']
DISPLAY=['Fresh','Milk','Grocery','Frozen','Detergents/paper','Delicatessen']
assert set(FEATURES+['Channel','Region']).issubset(df.columns)
print('Raw dataset shape:',df.shape)
print(df.head().to_string(index=False))
# %% [markdown]
# ## 1. Exploratory analysis and preprocessing
# Six non-negative annual spending variables are used, in the original unspecified monetary units (m.u.). Channel and Region are categorical context, not clustering features, labels or targets. Check missing values and duplicate records; use median imputation only if necessary. Preserve legitimate high-value customers. Log1p reduces skew; standardization gives each transformed feature comparable variance.
# %%
raw=df[FEATURES].copy()
missing=int(raw.isna().sum().sum())
duplicates=int(df.duplicated().sum())
negative=int(raw.lt(0).sum().sum())
assert negative==0, 'Unexpected negative spending'
# The supplied dataset has no missing values or duplicates. Do not drop legitimate records.
filled=raw.fillna(raw.median())
summary=raw.describe().T
summary['raw_skew']=raw.skew()
summary['log_skew']=np.log1p(filled).skew()
summary.to_csv(OUT/'eda_summary.csv')
print('Missing spending cells:',missing,'| Exact duplicate rows:',duplicates,'| Negative values:',negative)
print(summary[['mean','50%','std','min','max','raw_skew','log_skew']].round(2).to_string())
log=np.log1p(filled)
scaler=StandardScaler()
X=scaler.fit_transform(log)
print('Scaled means:',X.mean(axis=0).round(6),'Scaled SD:',X.std(axis=0).round(6))
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','figure.dpi':150})
C=['#237A80','#D77B4D']
def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight',facecolor='white')
    plt.show()
    plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9.4,3.5))
ax[0].boxplot([filled[c] for c in FEATURES],tick_labels=DISPLAY,vert=True,showfliers=True,
              patch_artist=True,boxprops={'facecolor':'#ABD2D3'},medianprops={'color':'#17354C','linewidth':1.5},
              flierprops={'markersize':2.5,'alpha':.5})
ax[0].set_yscale('log');ax[0].tick_params(axis='x',rotation=35,labelsize=8)
ax[0].set_ylabel('Annual spend (m.u., log axis)');ax[0].set_title('A. Spending distributions')
cor=log.corr();cor.to_csv(OUT/'log_correlation.csv')
im=ax[1].imshow(cor,vmin=-1,vmax=1,cmap='RdBu_r')
for i in range(6):
    for j in range(6):ax[1].text(j,i,f'{cor.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7.8,color='white' if abs(cor.iloc[i,j])>.65 else '#172d3b')
ax[1].set_xticks(range(6),DISPLAY,rotation=35,ha='right',fontsize=8)
ax[1].set_yticks(range(6),DISPLAY,fontsize=8);ax[1].set_title('B. Log-spend correlations')
fig.colorbar(im,ax=ax[1],shrink=.7,label='Pearson r')
save(fig,'eda')
# %% [markdown]
# ## 2. Dimensionality reduction (PCA)
# Fit PCA on the standardized log-spending features. Use PC1 and PC2 for visualization only; both algorithms and validation metrics operate in the full six-dimensional transformed space, avoiding distortions from dropping other components.
# %%
pca=PCA(random_state=SEED)
Z=pca.fit_transform(X)
ev=pd.DataFrame({'PC':np.arange(1,7),'Explained ratio':pca.explained_variance_ratio_,
                 'Cumulative ratio':pca.explained_variance_ratio_.cumsum()})
ev.to_csv(OUT/'pca_variance.csv',index=False)
loadings=pd.DataFrame(pca.components_.T,index=FEATURES,columns=[f'PC{i}' for i in range(1,7)])
loadings.to_csv(OUT/'pca_loadings.csv')
print(ev.round(4).to_string(index=False)); print('PC1/PC2 loadings:\n',loadings[['PC1','PC2']].round(3).to_string())
fig,ax=plt.subplots(figsize=(7.2,2.6))
xx=np.arange(1,7)
ax.bar(xx,ev['Explained ratio']*100,color='#237A80',label='Individual')
ax.plot(xx,ev['Cumulative ratio']*100,'o-',color='#D77B4D',label='Cumulative')
for i,v in enumerate(ev['Explained ratio']*100): ax.text(i+1,v+2,f'{v:.1f}%',ha='center',fontsize=8.5)
ax.set(xticks=xx,xticklabels=[f'PC{i}' for i in xx],ylabel='Variance explained (%)',ylim=(0,108),title='PCA: variance explained');ax.legend(frameon=False,loc='center right')
save(fig,'pca_variance')
# %% [markdown]
# ## 3. Clustering and internal validation
# Compare K-Means (Euclidean centroids; 30 initializations, seed 42) and agglomerative hierarchical clustering with Ward linkage (minimizes the increase in within-cluster variance). Examine k=2..8 for both, plus K-Means inertia at k=1 for the elbow. Silhouette is the primary criterion: higher indicates more compact and separated clusters. Calinski-Harabasz (higher) and Davies-Bouldin (lower) provide supporting evidence. Select the maximum silhouette, with a preference for smaller k only in case of an exact tie.
# %%
def fit_kmeans(k,seed=SEED,n_init=30):
    return KMeans(n_clusters=k,random_state=seed,n_init=n_init,algorithm='lloyd')
def fit_ward(k):
    return AgglomerativeClustering(n_clusters=k,linkage='ward',metric='euclidean')
rows=[]; assignments={}; inertia=[]
# Restrict native numerical threads for deterministic and fast small-data runs.
with threadpool_limits(limits=1):
    for k in range(1,9):
        km=fit_kmeans(k); lab=km.fit_predict(X); inertia.append(float(km.inertia_))
        if k==1: continue
        for method,labels in [('K-Means',lab),('Ward',fit_ward(k).fit_predict(X))]:
            assignments[(method,k)]=labels
            rows.append({'Method':method,'k':k,'Silhouette':silhouette_score(X,labels),
                         'Calinski-Harabasz':calinski_harabasz_score(X,labels),
                         'Davies-Bouldin':davies_bouldin_score(X,labels),
                         'Min cluster size':int(np.bincount(labels).min())})
val=pd.DataFrame(rows);val.to_csv(OUT/'validation_metrics.csv',index=False)
elbow=pd.DataFrame({'k':range(1,9),'Inertia':inertia})
# Descriptive elbow proxy: maximum normalized vertical gap from endpoint chord.
x=np.linspace(0,1,8); y=(np.array(inertia)-inertia[-1])/(inertia[0]-inertia[-1])
elbow_k=int(np.argmax((1-x)-y)+1)
elbow.to_csv(OUT/'elbow.csv',index=False)
best=val.sort_values(['Silhouette','k'],ascending=[False,True]).iloc[0]
k=int(best.k); method=best.Method
print(val.round(3).to_string(index=False))
print('Elbow proxy k:',elbow_k,'| Selected:',method,'k=',k,'silhouette=',round(best.Silhouette,3))
fig,ax=plt.subplots(1,2,figsize=(9.3,3.25))
ax[0].plot(elbow.k,elbow.Inertia,'o-',color=C[0]);ax[0].axvline(elbow_k,ls='--',color=C[1],label=f'Elbow proxy: k={elbow_k}')
ax[0].set(xlabel='Number of clusters (k)',ylabel='Inertia (within-cluster SSE)',title='A. K-Means elbow',xticks=range(1,9));ax[0].legend(frameon=False,fontsize=8.5)
for meth,color in zip(['K-Means','Ward'],C):
    q=val[val.Method==meth];ax[1].plot(q.k,q.Silhouette,'o-',label=meth,color=color)
ax[1].axvline(k,ls='--',color='#7B8791',lw=1)
ax[1].set(xlabel='Number of clusters (k)',ylabel='Silhouette score',title='B. Internal cluster separation',xticks=range(2,9),ylim=(0,.36));ax[1].legend(frameon=False,fontsize=8.5)
save(fig,'validation')
# %% [markdown]
# ## 4. Align labels and visualize both clustering methods
# Cluster IDs are arbitrary. For the selected two-cluster solution, relabel clusters according to ascending median Grocery spending, only for report readability. The resulting names identify commercial profiles rather than known labels.
# %%
assert k==2, 'The reported two-segment interpretation is specific to this dataset/run.'
NAMES=['Fresh & frozen specialists','Grocery & household buyers']
def aligned_labels(labels):
    order=raw.assign(c=labels).groupby('c')['Grocery'].median().sort_values().index
    mapping={old:new for new,old in enumerate(order)}
    return np.array([mapping[l] for l in labels])
aligned={meth:aligned_labels(assignments[(meth,k)]) for meth in ['K-Means','Ward']}
fig,ax=plt.subplots(1,2,figsize=(9.4,3.65),sharex=True,sharey=True)
for a,(meth,labels) in zip(ax,aligned.items()):
    for i,color in enumerate(C):
        pts=Z[labels==i,:2]
        a.scatter(pts[:,0],pts[:,1],s=14,color=color,alpha=.62,edgecolors='none',
                  label=f'Segment {i+1} (n={len(pts)})')
    a.set_title(meth+f' (k={k})')
    a.set_xlabel(f'PC1 ({ev.iloc[0]["Explained ratio"]:.1%})')
    a.legend(frameon=True,fontsize=8,loc='upper left')
ax[0].set_ylabel(f'PC2 ({ev.iloc[1]["Explained ratio"]:.1%})')
save(fig,'pca_clusters')
ari=float(adjusted_rand_score(aligned['K-Means'],aligned['Ward']))
agreement=float(np.mean(aligned['K-Means']==aligned['Ward']))
cross=pd.crosstab(pd.Series(aligned['K-Means']+1,name='K-Means'),pd.Series(aligned['Ward']+1,name='Ward'))
cross.to_csv(OUT/'method_agreement.csv');print('Adjusted Rand Index:',round(ari,3),'Aligned assignment agreement:',f'{agreement:.1%}')
print(cross.to_string())
# Repeated-fit stability of K-Means on the same records, not external validation.
with threadpool_limits(limits=1):
    stability=[adjusted_rand_score(aligned['K-Means'],fit_kmeans(k,seed=i,n_init=30).fit_predict(X)) for i in range(10)]
print('K-Means ARI vs seed 42, 10 random seeds: mean',round(np.mean(stability),3),'min',round(np.min(stability),3))
pd.DataFrame({'Seed':range(10),'ARI':stability}).to_csv(OUT/'seed_stability.csv',index=False)
# %% [markdown]
# ## 5. Segment profiling and business interpretation
# Use unscaled annual spending for practical interpretation; medians are robust to extreme purchases. Means and medians for both methods are saved. Channel is used only as a post-clustering descriptive cross-check; UCI codes 1 = Horeca (hotel, restaurant, cafe) and 2 = retail.
# %%
profile_rows=[]
for meth,labels in aligned.items():
    for i,name in enumerate(NAMES):
        sub=df.loc[labels==i]
        rec={'Method':meth,'Segment':i+1,'Name':name,'n':len(sub),'Share':len(sub)/len(df),
             'Horeca share':(sub.Channel==1).mean(),'Retail share':(sub.Channel==2).mean()}
        for f in FEATURES:
            rec[f+' median']=sub[f].median();rec[f+' mean']=sub[f].mean()
        profile_rows.append(rec)
profiles=pd.DataFrame(profile_rows)
profiles.to_csv(OUT/'segment_profiles.csv',index=False)
cols=['Method','Name','n','Share','Horeca share','Retail share']+[f+' median' for f in FEATURES]
print(profiles[cols].round(3).to_string(index=False))
seg=profiles[profiles.Method==method].reset_index(drop=True)
fig,ax=plt.subplots(figsize=(8.6,3.5))
xx=np.arange(6);w=.36
for i,color in enumerate(C):
    vals=[seg.loc[i,f+' median'] for f in FEATURES]
    bars=ax.bar(xx+(-.5+i)*w,vals,w,color=color,label=f'{NAMES[i]} (n={seg.loc[i,"n"]})')
    ax.bar_label(bars,labels=[f'{v:,.0f}' for v in vals],padding=3,fontsize=7.2,rotation=0)
ax.set_xticks(xx,DISPLAY,rotation=20,ha='right');ax.set_ylabel('Median annual spending (m.u.)');ax.set_ylim(0,14000)
ax.set_title(f'{method}: original-spending segment profiles');ax.legend(frameon=False,fontsize=8.5)
save(fig,'segment_profiles')
df.assign(KMeans_segment=aligned['K-Means']+1,Ward_segment=aligned['Ward']+1).to_csv(OUT/'cluster_assignments.csv',index=False)
# Final machine-readable results allow reproducible report tables.
s={'dataset_rows':len(df),'dataset_columns':df.shape[1],'numeric_features':len(FEATURES),
   'missing':missing,'duplicates':duplicates,'negative':negative,'seed':SEED,'k':k,'selected':method,
   'pc1':float(ev.iloc[0]['Explained ratio']),'pc2':float(ev.iloc[1]['Explained ratio']),
   'pca_2d':float(ev.iloc[1]['Cumulative ratio']),'elbow_k':elbow_k,'method_ari':ari,
   'aligned_agreement':agreement,'stability_mean':float(np.mean(stability)),
   'stability_min':float(np.min(stability)),'sklearn':sklearn_version,'pandas':pd.__version__,'numpy':np.__version__}
(OUT/'summary.json').write_text(json.dumps(s,indent=2))
print(json.dumps(s,indent=2))
# %% [markdown]
# ## 6. Conclusion and recommended actions
# The dominant profiles distinguish a fresh/frozen-oriented group from a grocery/household-oriented group. For the first, pilot fresh and frozen assortment bundles, standing orders and cold-chain service improvements. For the second, test grocery/milk/paper replenishment bundles, volume tiers and inventory reminders. Compare business outcomes with a control group before expanding. Choose the method based on internal validation, business profiles, stability and ease of assigning new customers; silhouette values indicate substantial overlap rather than clean natural categories. This single-dataset snapshot cannot establish causation, response to offers, lifetime value or retention probability.
