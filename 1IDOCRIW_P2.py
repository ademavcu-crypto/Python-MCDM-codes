import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ranks1 = [1, 5, 3, 2, 4]  #TOPSIS   ALTERNATİVES: A1 A2 A3 A4 A5
ranks2 = [1, 5, 3, 2, 4]  #VIKOR
ranks3 = [1, 3, 4, 2, 5]  #MARCOS
ranks4 = [1, 4, 3, 2, 5]  #WASPAS
ranks5 = [1, 5, 3, 2, 4]  #EDAS
ranks6 = [5, 4, 3, 1, 2]  #COCOSO

ranks_matrix = np.array([ranks1, ranks2, ranks3,ranks4,ranks5,ranks6]).T
alternatives = ['A1', 'A2', 'A3', 'A4', 'A5']

def calculate_copeland(matrix):
    n_alts = matrix.shape[0]
    scores = np.zeros(n_alts)
    for i in range(n_alts):
        for j in range(n_alts):
            if i == j: continue
            wins = np.sum(matrix[i, :] < matrix[j, :])
            losses = np.sum(matrix[i, :] > matrix[j, :])
            if wins > losses:
                scores[i] += 1
            elif wins < losses:
                scores[i] -= 1

    temp = (-scores).argsort()
    ranks = np.empty_like(temp)
    ranks[temp] = np.arange(1, n_alts + 1)
    return scores, ranks

scores, final_ranks = calculate_copeland(ranks_matrix)

display_values = [(8 - r + 1) for r in final_ranks]

plt.figure(figsize=(10, 6), dpi=120)
bars = plt.bar(alternatives, display_values, color='#20B2AA', edgecolor='black')

for bar, rank in zip(bars, final_ranks):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
             f'Rank: {rank}', ha='center', va='bottom', fontweight='bold')

plt.title('Consensus Ranking Results (Copeland Method)', fontsize=14, fontweight='bold')
plt.xlabel('Alternatives', fontsize=12, fontweight='bold')
plt.ylabel('Ranking Priority (Higher is Better)', fontsize=12, fontweight='bold')

plt.ylim(0, 9)
plt.yticks([])  # Clean look
plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()

plt.show()

results_df = pd.DataFrame({'Copeland_Score': scores, 'Final_Rank': final_ranks}, index=alternatives)
print("Copeland Consensus Results:")
print(results_df.sort_values('Final_Rank'))


