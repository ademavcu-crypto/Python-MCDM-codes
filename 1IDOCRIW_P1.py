import subprocess
import pandas as pd
import numpy as np
from pymcdm.methods import TOPSIS, VIKOR, MARCOS, WASPAS,EDAS,COCOSO
from pymcdm import weights as w
from pymcdm.correlations import weighted_spearman
from pymcdm.helpers import correlation_matrix
from pymcdm import visuals
import matplotlib.pyplot as plt
from pymcdm.helpers import normalize_matrix
from pymcdm.normalizations import minmax_normalization


df = pd.read_csv('1IDOCRIW_natural_fibers.csv')
# Use only columns with numerical data
alts = df[df.columns[1:]].to_numpy()
print(df)
print("Decision matrix =","\n",alts)

types = np.array([-1, 1, 1, 1, -1, -1, 1, -1, 1])
weights = w.idocriw_weights(alts,types)
print("weights=","\n",weights)

n_matrix = normalize_matrix(alts, minmax_normalization, types)
print("---------------------------------")
print("normalization_matrix= ","\n", n_matrix)
print("---------------------------------")
print("---------------------------------")
print("weighted normalization_matrix= ","\n", n_matrix*weights)

methods = [TOPSIS(),VIKOR(),MARCOS(),WASPAS(),EDAS(),COCOSO()]

method_names = ['TOPSIS', 'VIKOR', 'MARCOS','WASPAS','EDAS','COCOSO']
prefs = []
ranks = []

print("Ranks of the methods (TOPSIS, VIKOR, MARCOS, WASPAS, EDAS, COCOSO)")
for method in methods:
    pref = method(alts, weights, types)
    rank = method.rank(pref)

    prefs.append(pref)
    ranks.append(rank)
a = [f'$A_{{{i + 1}}}$' for i in range(len(prefs[0]))]
b=pd.DataFrame(zip(*prefs), columns=method_names, index=a).round(3)
c=pd.DataFrame(zip(*ranks), columns=method_names, index=a).astype('int')
print(b)
print(c)

fig, ax = plt.subplots(figsize=(7, 3), dpi=150, tight_layout=True)
visuals.ranking_bar(ranks, labels=method_names, ax=ax)
plt.savefig('images/ranking_bar.pdf', bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(7, 3), dpi=150, tight_layout=True)
visuals.ranking_flows(ranks, labels=method_names, ax=ax)
plt.savefig('images/ranking_flows.pdf', bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(4, 4), dpi=150, tight_layout=True, subplot_kw=dict(projection='polar'))
visuals.polar_plot(ranks, labels=method_names, legend_ncol=2, ax=ax)
plt.savefig('images/polar_plot.pdf', bbox_inches='tight')
plt.show()

corr_matrix = correlation_matrix(np.array(ranks), weighted_spearman)

fig, ax = plt.subplots(figsize=(4, 4), dpi=150, tight_layout=True)
visuals.correlation_heatmap(corr_matrix,
                            labels=method_names,
                            labeltop=True,
                            cmap='Blues',
                            adapt_text_colors=['k', 'w'],
                            colorbar=True,
                            ax=ax)
plt.savefig('images/heatmap2.pdf', bbox_inches='tight')
plt.show()

print("Selection process finished successfully and you can run the 1IDOCRIW_P2.py file")

subprocess.run('1IDOCRIW_P2.py"', shell=True)