import pandas as pd
import matplotlib.pyplot as plt
import os

arquivo_csv = "historico_treinos.csv"

if not os.path.exists(arquivo_csv):
    print("Erro: Arquivo 'historico_treinos.csv' nao encontrado. Faca um treino primeiro!")
    exit()

# Lê os dados separados por ponto e vírgula
df = pd.read_csv(arquivo_csv, sep=";")

if len(df) == 0:
    print("O arquivo CSV esta vazio. Faca pelo menos um treino antes de gerar graficos.")
    exit()

# Cria colunas calculadas para análise
df["Total_Falhas"] = df["Falha_Guarda_Esq"] + df["Falha_Guarda_Dir"] + df["Falha_Joelhos"]

# Calcula uma nota de eficiência técnica (0 a 100%)
# Quanto mais golpes e menos falhas, maior a pontuação
df["Eficiencia_%"] = (df["Total_Socos"] / (df["Total_Socos"] + df["Total_Falhas"] + 0.001)) * 100
df["Sessao"] = [f"Treino {i+1}\n({data[:5]})" for i, data in enumerate(df["Data_Hora"])]

# Configura a janela com 2 gráficos (um em cima, outro embaixo)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
fig.suptitle("Evolucao Tecnica - Treinador de Boxe IA", fontsize=14, fontweight="bold")

# --- GRÁFICO 1: Evolução da Eficiência Técnica (%) ---
ax1.plot(df["Sessao"], df["Eficiencia_%"], marker="o", color="#2ecc71", linewidth=2.5, markersize=8)
ax1.set_title("Indice de Eficiencia Tecnica (%) - Quanto mais alto, melhor", fontsize=11)
ax1.set_ylabel("Eficiencia (%)")
ax1.set_ylim(0, 105)
ax1.grid(True, linestyle="--", alpha=0.5)

# Coloca o valor exato em cima de cada bolinha
for i, valor in enumerate(df["Eficiencia_%"]):
    ax1.annotate(f"{valor:.1f}%", (df["Sessao"][i], valor), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")

# --- GRÁFICO 2: Detalhamento de Falhas por Treino (Barras Empilhadas) ---
ax2.bar(df["Sessao"], df["Falha_Guarda_Esq"], label="Guarda Esq. Baixa", color="#e74c3c")
ax2.bar(df["Sessao"], df["Falha_Guarda_Dir"], bottom=df["Falha_Guarda_Esq"], label="Guarda Dir. Baixa", color="#e67e22")
bottom_joelhos = df["Falha_Guarda_Esq"] + df["Falha_Guarda_Dir"]
ax2.bar(df["Sessao"], df["Falha_Joelhos"], bottom=bottom_joelhos, label="Joelhos Esticados", color="#3498db")

ax2.set_title("Distribuicao de Erros por Sessao (Objetivo: diminuir as barras)", fontsize=11)
ax2.set_ylabel("Quantidade de Falhas")
ax2.legend()
ax2.grid(True, axis="y", linestyle="--", alpha=0.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
